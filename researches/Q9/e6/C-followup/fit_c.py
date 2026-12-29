"""One local body-only affine field + actual-geometry constraints, no author garment morphs."""
import sys,time,json,hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from local_control import prepare,summary
D=Path(__file__).resolve().parent;ROOT=D.parent
def dump(name,z):(D/name).write_text(json.dumps(z,indent=2,allow_nan=False)+'\n')
def main():
 canon=Path(sys.argv[1]);z=prepare(canon)
 from posed_glb import PosedGLB
 m=PosedGLB(ROOT/'private/B.glb') # B only, not actual author garment target
 a=z['a'];G=z['G'];GF=z['GF'];B=z['B'];w=z['w'];r=z['region'];faces=GF[z['faces']]
 # Use actual native geometry in mm for numerical conditioning.
 Gm=G*1000;Bm=B*1000;Y=z['Y']*1000;X=z['X'];XG=z['XG'];wt=z['wt']
 # Common ridge objective from actual local body observations, not measured authored garment.
 H=X.T@(wt[:,None]*X)+np.diag([1e-8,.12,.12,.12])
 theta0=np.array([np.linalg.solve(H,X.T@(wt[:,None]*v))for v in Y])
 # True actual neutral pose geometry and exact standard native joints/morph readback.
 bind=a['bind'];J=a['garment_J'].astype(int);W=a['garment_W'].astype('f4').astype(float);W/=W.sum(1,keepdims=True)
 pose={}
 for name,clip in [('rest',None),('bend','Bend'),('side','Side')]:
  world=m.world(moved=m._at_time(clip,1)if clip else {})
  # Inverse bind as actually stored in the ordinary B GLB.
  skin=m.doc['skins'][0];ib=m.array(skin['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1)
  M=np.array([world[n]for n in skin['joints']])@ib
  mm=np.einsum('vj,vjab->vab',W,M[J]);R=mm[:,:3,:3];t=mm[:,:3,3]*1000
  neutral=np.einsum('vab,vb->va',R,Gm)+t
  face=neutral[faces];n=np.cross(face[:,1]-face[:,0],face[:,2]-face[:,0]);norm=np.linalg.norm(n,axis=1)
  # Original actual neutral/native posed facet support; inherited invalid <.01mm² excluded from the fit constraints only.
  good=norm>=.02;assert good.any()
  edge=z['edges'][np.isin(z['edges'],r).any(1)];length=np.linalg.norm(neutral[edge[:,1]]-neutral[edge[:,0]],axis=1);eg=length>=.1
  pose[name]={'R':R,'t':t,'neutral':neutral,'n':n[good]/norm[good,None],'norm':norm[good],'faces':faces[good],'edges':edge[eg],'edge2':length[eg]**2,'clip':clip,'excluded_small_faces':int((~good).sum()),'excluded_short_edges':int((~eg).sum())}
 S=[]
 # Existing original single/full combined states used as development constraints only.
 from geometry import bind_rest,frame
 ii,bb,off,_=bind_rest(z['P'],z['F'],G)
 for name,v in [('chest',(1,0)),('spine',(0,1)),('both',(1,1))]:
  for pn,pp in pose.items():
   body=next(s.points for s in m.parts(morphs=dict(zip(['Chest_L','Spine_L'],v)),clip=pp['clip'],time=1 if pp['clip'] else 0)if s.name=='body/0')
   bm=np.load(ROOT/'private/B-raw-map.npz')['body_raw'];_,first=np.unique(bm,return_index=True);body=body[first]*1000
   tri=body[z['F'][ii[r]]];anchor=np.einsum('ni,nij->nj',bb[r],tri);outward=frame(tri)[:,:,2]
   S.append((v,pp,anchor,outward))
 def keys(theta):
  v=theta.reshape(2,4,3);d=Bm.copy()
  for k in range(2):d[k,r]=Bm[k,r]+w[r,None]*(XG[r]@v[k]-Bm[k,r])
  return d
 def objective(theta):
  v=theta.reshape(2,4,3);delta=np.array([X@v[k]-Y[k]for k in range(2)]);k=keys(theta)
  return float(np.sum(wt[None,:,None]*delta**2)/np.sum(wt)+.12*np.sum(v[:,1:]**2)/np.sum(wt)+.02*np.mean((k[:,r]-Bm[:,r])**2))
 def constraints(theta):
  k=keys(theta);out=[]
  for v,pp,anchor,outward in S:
   pts=Gm+v[0]*k[0]+v[1]*k[1];p=np.einsum('vab,vb->va',pp['R'],pts)+pp['t'];f=p[pp['faces']]
   n=np.cross(f[:,1]-f[:,0],f[:,2]-f[:,0]);ratio=(n*pp['n']).sum(1)/pp['norm']
   ed=pp['edges'];e=((p[ed[:,1]]-p[ed[:,0]])**2).sum(1)/pp['edge2']
   gap=((p[r]-anchor)*outward).sum(1)
   out.extend([ratio-.40,e-.45**2,1.80**2-e,(gap-.50)/3])
  v=theta.reshape(2,4,3)
  out.append(np.array([np.linalg.det(np.eye(3)+x[1:].T/25)-.60 for x in v]))
  return np.concatenate(out)
 start=time.perf_counter();c0=constraints(theta0.ravel())
 fit=minimize(objective,theta0.ravel(),method='SLSQP',bounds=[(-25,25)]*theta0.size,constraints=[{'type':'ineq','fun':constraints}],options={'maxiter':80,'ftol':1e-9,'disp':False})
 con=constraints(fit.x)
 report={'support':summary(z),'method':'Body-only weighted affine displacement gradient, exact B outside actual local region. Shared core, smooth 3-ring collar. Actual pose-neutral signed area≥.40 and local edge length ratio .45..1.80, body bound triangle gap≥.5mm, positive determinant≥.60, fixed ±25mm coefficients. One SLSQP solve. Historical development states only, no authored target deltas.','initial_constraints_min':float(c0.min()),'constraints_count':len(con),'final_constraints_min':float(con.min()),'success':bool(fit.success),'iterations':int(fit.nit),'status':int(fit.status),'message':str(fit.message),'wall_s':time.perf_counter()-start,'objective_initial':objective(theta0.ravel()),'objective_final':float(fit.fun),'neutral_pose_constraints':{k:{'facets':len(v['faces']),'edges':len(v['edges']),'excluded_small_faces':v['excluded_small_faces'],'excluded_short_edges':v['excluded_short_edges']}for k,v in pose.items()}}
 if not fit.success or con.min() < -1e-6:
  dump('fit-c-receipt.json',report|{'candidate_generated':False});print(report);return
 out=B.copy();out[:,r]=keys(fit.x)[:,r]/1000;fixed=np.setdiff1d(np.arange(len(G)),r)
 assert np.array_equal(out[:,fixed],B[:,fixed]);assert np.array_equal(out[:,z['rim']],B[:,z['rim']])
 if np.max(np.linalg.norm(out-B,axis=2))> .005:
  dump('fit-c-receipt.json',report|{'candidate_generated':False,'reason':'predeclared 5mm local correction limit exceeded'});return
 (D/'private').mkdir(exist_ok=True,mode=0o700);np.savez_compressed(D/'private/C-keys.npz',keys=out);report.update(candidate_generated=True,max_edit_mm=float(np.max(np.linalg.norm(out-B,axis=2))*1000),unchanged_rows=len(fixed),protected_openings=len(z['rim']),keys_sha256=hashlib.sha256((D/'private/C-keys.npz').read_bytes()).hexdigest())
 dump('fit-c-receipt.json',report);print(report,flush=True)
if __name__=='__main__':main()
