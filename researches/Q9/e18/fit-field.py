"""One bounded compact anatomical field fit from actual observed native visible depth."""
import sys,json,hashlib,importlib.util,time
from pathlib import Path
import numpy as np
from scipy.optimize import lsq_linear
import render
D=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('chart',D/'chart.py');chart=importlib.util.module_from_spec(s);s.loader.exec_module(chart)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def basis(Q,active,poly):
 di=chart.distance(Q,poly);fade=chart.smooth(di/.018);out=[]
 for a in active:
  rho=np.linalg.norm((Q-np.array(a['center']))/np.array(a['radii']),axis=1);r=np.minimum(1,rho);out.append((1-r)**4*(4*r+1)*fade)
 return np.asarray(out).T
def main():
 t=time.monotonic();a=np.load(D/'A-geometry.npz');ob=np.load(D/'observation/rim-rig.npz');cfg=json.load(open(D/'observation/packet.json'));S,span=cfg['res'],cfg['span_m'];px=span/S
 P=a['P']+ob['origin'];F=a['F'];pts=[];counts=[]
 for i,v in enumerate(cfg['train_views']):
  p=D/'observation'/f'visible-{i}.npz';assert sha(p)==cfg['captures'][str(i)]['private_depth_sha'];z=np.load(p);yy,xx=np.where(z['mask']);ok=(yy%4==0)&(xx%4==0);yy,xx=yy[ok],xx[ok]
  # Cap each view equally (deterministic evenly spaced raster rows among valid points).
  if len(xx)>2500:
   ii=np.linspace(0,len(xx)-1,2500).astype(int);yy,xx=yy[ii],xx[ii]
  X=np.c_[(xx+.5-S/2)*px,(S/2-yy-.5)*px,z['depth'][yy,xx]]@render.basis(*v).T+ob['origin'];rr=chart.ray(X[:,:2],P,F);ok=np.array([q[0] is not None for q in rr]);yy0=np.array([q[0]for q in rr if q[0] is not None]);Y=X[ok];pts.append(np.c_[Y[:,:2],Y[:,2]-yy0]);counts.append({'view':i,'selected':len(X),'covered':len(Y)})
 q=np.vstack(pts);X=q[:,:2];e=q[:,2];x,y=X.T
 windows=[('chest_L',(-.060<=x)&(x<=-.018)&(y>=.915)&(y<=.963),'positive',(.032,.036)),('chest_R',(.018<=x)&(x<=.060)&(y>=.915)&(y<=.963),'positive',(.032,.036)),('sternum',(abs(x)<=.016)&(y>=.905)&(y<=.963),'negative',(.021,.046)),('abdomen',(abs(x)<=.050)&(y>=.790)&(y<=.910),'signed',(.055,.065)),('navel',(abs(x)<=.016)&(y>=.800)&(y<=.875),'negative',(.014,.018))]
 active=[];status=[]
 for n,m,sign,rad in windows:
  v=e[m];n0=len(v)
  if n0<30:status.append({'name':n,'active':False,'count':n0,'why':'support<30'});continue
  q20,q80=np.quantile(v,[.20,.80]);sg=1 if (sign=='positive' or(sign=='signed'and q80>=-q20))else -1
  s0=q80 if sg==1 else q20
  mask=(v>=s0)if sg==1 else(v<=s0)
  if sg*s0<=.001:status.append({'name':n,'active':False,'count':n0,'why':'visible signed residual not robustly >1mm'});continue
  z=X[m][mask];w=np.abs(v[mask]);center=np.average(z,axis=0,weights=w);active.append({'name':n,'center':center.tolist(),'radii':rad,'sign':sg,'quantile_mm':float(s0*1000),'support':n0});status.append({'name':n,'active':True,'count':n0,'quantile_mm':float(s0*1000),'sign':sg})
 assert len(active)>=2,'not enough qualified distinct depth cues'
 poly=P[:116,:2];M=basis(X,active,poly);ridge=np.sqrt(len(X))*.05;lo=[0 if z['sign']>0 else -.02 for z in active];hi=[.02 if z['sign']>0 else 0 for z in active]
 rr=lsq_linear(np.vstack([M,np.eye(len(active))*ridge]),np.r_[e,np.zeros(len(active))],bounds=(lo,hi),method='trf',tol=1e-10,max_iter=100)
 assert rr.success;coef=rr.x;V=basis(P[:,:2],active,poly);delta=V@coef
 ed=np.unique(np.sort(np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]),axis=1),axis=0);slope=np.max(abs(delta[ed[:,0]]-delta[ed[:,1]])/np.linalg.norm(P[ed[:,0],:2]-P[ed[:,1],:2],axis=1));scale=min(1.,.018/max(abs(delta).max(),1e-15),.7/max(slope,1e-15));coef*=scale;delta=V@coef;assert np.max(abs(delta[:116]))<1e-10
 Q=P.copy();Q[:,2]+=delta;Q[:116]=ob['rim_P'];np.savez_compressed(D/'C-geometry.npz',P=Q-ob['origin'],F=F,W=a['W'],cuff=a['cuff'],chart=a['chart'],boundary_distance=a['boundary_distance'])
 np.savez_compressed(D/'field-private.npz',sample_X=X,residual=e,coeff=coef,delta=delta)
 (D/'field-layout-private.json').write_text(json.dumps(active,indent=2)+'\n')
 pred=M@coef;rec={'source_visible_training_points':len(X),'actual_by_view':counts,'field_qualification':status,'active_field_count':len(active),'actual_bounded_solve_success':bool(rr.success),'actual_solve_iterations':int(rr.nit),'initial_visible_z_residual_RMS_mm':float(np.sqrt(np.mean(e*e))*1000),'C_visible_z_residual_RMS_mm':float(np.sqrt(np.mean((e-pred)**2))*1000),'max_final_delta_mm':float(np.max(abs(delta))*1000),'max_delta_edge_slope':float(slope*scale),'stiffness_global_scale':float(scale),'same_XY_I_W_cuff':True,'geometry_sha':sha(D/'C-geometry.npz'),'field_layout_private_sha':sha(D/'field-layout-private.json'),'fit_seconds':time.monotonic()-t}
 (D/'C-fit-receipt.json').write_text(json.dumps(rec,indent=2)+'\n');print(rec,flush=True)
if __name__=='__main__':main()
