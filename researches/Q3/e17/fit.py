"""Three fixed source-free rank arms; native source truth not imported or read."""
from pathlib import Path
import numpy as np,hashlib,json,ast,collections,time,os
from scipy.optimize import minimize
H=Path(__file__).resolve().parent;E=Path(os.environ['ANIMAKE_E16_REPLAY']).resolve(strict=True);E11=Path(os.environ['ANIMAKE_E11_REPLAY']).resolve(strict=True);E15=Path(os.environ['ANIMAKE_E15_REPORT']).resolve(strict=True);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def fn(p,n):
 q=next(a for a in ast.parse(p.read_text()).body if isinstance(a,ast.FunctionDef)and a.name==n);ns={'np':np,'collections':collections};exec(compile(ast.Module(body=[q],type_ignores=[]),str(p),'exec'),ns);return ns[n]
sections=fn(E15/'fit.py','sections');fps=fn(E11/'fit.py','farthest');frame=fn(E/'fit.py','shared_frame');R=json.loads((H/'prepared/receipt.json').read_text());assert R['source_depth_fit_read']==False and sha(H/'prepared/rank-observation-packet.npz')==R['rank_packet_sha256'];z=np.load(H/'prepared/rank-observation-packet.npz',allow_pickle=False);P,L,obs,cp,cw,dp,dw,axes,target,span=[z[k]for k in ('P0','labels','observations','C_pairs','C_weights','D_pairs','D_weights','axes','target_m','span_m')];K=len(R['target_ids']);px=float(span)/128;bound=.015/px;n=len(P);oi,ov,oy,ox=obs.T;ou=axes[ov,0];ovv=axes[ov,1];x0=np.sum((P[oi]-target)*ou,axis=1)/px - (ox+.5-64);y0=np.sum((P[oi]-target)*ovv,axis=1)/px-(64-oy-.5);count=np.bincount(oi,minlength=n);assert np.all(count>0);ow=1/count[oi];reg=(px/.015)**2
ci,cj,cv,cs=cp.T;cb=axes[cv,2];c0=np.sum((P[ci]-P[cj])*cb,axis=1)/px;di=dp[:,0].astype(int);dv=dp[:,1].astype(int);ds=dp[:,2];dc=dp[:,3];db=axes[dv,2];d0=(np.sum((P[di]-target)*db,axis=1)-dc)/px
assert len(cp)>=50 and len(dp)>=50 and len(np.unique(L[ci]))>=3 and len(np.unique(L[di]))>=3

def rank_stats(delta,arm):
 if arm=='C':diff=c0+np.sum((delta[ci]-delta[cj])*cb,1);s=cs;w=cw
 elif arm=='D':diff=d0+np.sum(delta[di]*db,1);s=ds;w=dw
 else:return {'weighted_loss':0.,'violating':0,'pairs':0},np.zeros_like(delta)
 h=np.maximum(0,-s*diff);loss=float(np.sum(w*h*h));grad=np.zeros_like(delta);g=(-2*w*s*h)
 if arm=='C':np.add.at(grad,ci,g[:,None]*cb);np.add.at(grad,cj,-g[:,None]*cb)
 else:np.add.at(grad,di,g[:,None]*db)
 return {'weighted_loss':loss,'violating':int(np.sum(h>1e-10)),'pairs':len(h),'weighted_mean_positive_violation_px':float(np.sum(w*h)/np.sum(w))},grad

def obj(delta,arm):
 d=delta.reshape(n,3);u=x0+np.sum(d[oi]*ou,1);v=y0+np.sum(d[oi]*ovv,1);twod=float(np.sum(ow*(u*u+v*v)));prior=float(reg*np.sum(d*d));G=2*reg*d;np.add.at(G,oi,2*ow[:,None]*(u[:,None]*ou+v[:,None]*ovv));rank,rg=rank_stats(d,arm);return twod+prior+2*rank['weighted_loss'],(G+2*rg).ravel()

def component_loss(delta):
 u=x0+np.sum(delta[oi]*ou,1);v=y0+np.sum(delta[oi]*ovv,1);return {'weighted_2d_ray_residual_loss':float(np.sum(ow*(u*u+v*v))),'prior_displacement_loss':float(reg*np.sum(delta*delta)),'observation_pixel_RMS':float(np.sqrt(np.mean(u*u+v*v))),'both_rank_loss':{k:rank_stats(delta,k)[0]for k in ('C','D')}}
O=H/'fit';assert not O.exists();O.mkdir(mode=0o700);samples={};frames={};groups=[]
for g in range(1,K+1):
 p=np.flatnonzero(L==g);cap=min(120,len(p));assert cap>=18;q=p[fps(P[p],cap)];o,u=frame(P[q]);samples[g]=q;frames[g]=(o,u);groups.append({'id':g,'native_mass':R['target_ids'][g-1],'original_support_count':len(p),'sample_cap':cap,'original_sample_id_sha256':hashlib.sha256(q.tobytes()).hexdigest(),'frame_origin':o.tolist(),'frame_axes':u.tolist(),'row_count':17,'triangle_cap':64})
receipts={};fits={};start=np.zeros(n*3);start_report=component_loss(start.reshape(n,3))
for arm in ('A','C','D'):
 st=time.perf_counter();res=minimize(obj,start.copy(),args=(arm,),method='L-BFGS-B',jac=True,bounds=[(-bound,bound)]*(n*3),options={'maxiter':100,'maxls':20,'ftol':1e-12,'gtol':1e-7});delta=res.x.reshape(n,3);assert np.isfinite(delta).all()and np.max(np.abs(delta))<=bound+1e-8;X=P+delta*px;parts=[];ids=[];receipt={'optimizer_iterations':int(res.nit),'objective_evaluations':int(res.nfev),'success_convergence':bool(res.success),'status':int(res.status),'message':str(res.message),'objective':float(res.fun),'loss_components':component_loss(delta),'mean_actual_point_shift_mm':float(np.linalg.norm(delta*px,axis=1).mean()*1000),'max_actual_point_shift_mm':float(np.linalg.norm(delta*px,axis=1).max()*1000),'max_axis_displacement_mm':float(np.abs(delta*px).max()*1000)}
 for g,q in samples.items():
  o,u=frames[g];S=X[q];T,V,F,R0=sections((S-o)@u.T,17);T=T@u+o;V=V@u+o;assert len(T)==64 and np.isfinite(T).all();parts.append(T);ids.extend([g]*len(T));np.savez_compressed(O/f'{arm}-rails-{g}.npz',vertices=V,faces=F)
 T=np.concatenate(parts);I=np.array(ids,np.uint8);assert len(T)==len(I)==320;np.save(O/f'{arm}-triangles.npy',T,allow_pickle=False);np.save(O/f'{arm}-ids.npy',I,allow_pickle=False);np.save(O/f'{arm}-adjusted-points.npy',X,allow_pickle=False);receipt.update(mesh_sha256=sha(O/f'{arm}-triangles.npy'),ids_sha256=sha(O/f'{arm}-ids.npy'),adjusted_points_sha256=sha(O/f'{arm}-adjusted-points.npy'),triangles=len(T),total_fit_seconds=time.perf_counter()-st);receipts[arm]=receipt;fits[arm]=delta;print(arm,receipt['optimizer_iterations'],receipt['mean_actual_point_shift_mm'],receipt['loss_components'],flush=True)
for arm in ('C','D'):
 a=rank_stats(fits['A'],arm)[0];b=rank_stats(fits[arm],arm)[0];receipts[arm]['same_rank_on_A']=a;receipts[arm]['same_rank_on_rank_arm']=b;receipts[arm]['relative_rank_loss_reduction_vs_A']=1-b['weighted_loss']/a['weighted_loss']if a['weighted_loss']>1e-10 else None
out={'schema':'Q3-e17-rank-only-source-free-fit-v1','packet_sha256':R['rank_packet_sha256'],'no_native_depth_or_held_read':True,'same_origin_and_group_sample_indices_shared':True,'same_triangles_all_three':320,'groups':groups,'initial_components':start_report,'arms':receipts,'actual_optimizer_budget_maxiter':100,'actual_rank_hinge_margin_zero':True};(O/'fit-receipt.json').write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n');print('fit receipt',sha(O/'fit-receipt.json'))
