"""Fit cue ellipsoids from prepared visible semantic masks + coarse context only."""
import argparse,json,pathlib,time,math,hashlib
import numpy as np
from scipy.optimize import differential_evolution
from PIL import Image
from source_capture import C,sha,write,load_context,raster
W=C['raster']
def as_camera(cam):
 return np.asarray(cam['R']),np.asarray(cam['target']),float(cam['scale'])
def mask_frame(x,cam,dep,margin=0.):
 # Analytic ray and projected support bbox of axis-aligned ellipsoid.
 x=np.asarray(x,float);R,t,s=as_camera(cam);center=x[:3];r=x[3:]
 assert (r>0).all()
 c=(center-t)@R.T;extent=np.sqrt((R[:2]**2)@(r*r))*s
 pix=np.array([W/2+c[0]*s,W/2-c[1]*s])
 lo=np.maximum(0,np.floor(pix-extent-1).astype(int));hi=np.minimum(W,np.ceil(pix+extent+1).astype(int))
 if (hi<=lo).any():return (slice(0,0),slice(0,0)),np.empty((0,0),bool)
 u=(np.arange(lo[0],hi[0])+.5-W/2)/s;v=(W/2-np.arange(lo[1],hi[1])-.5)/s
 X=(t-center)+u[None,:,None]*R[0]+v[:,None,None]*R[1]
 d=R[2]/r;X=X/r;aa=np.dot(d,d);bb=np.einsum('ijk,k->ij',X,d);cc=np.einsum('ijk,ijk->ij',X,X)-1;disc=bb*bb-aa*cc
 root=(-bb+np.sqrt(np.maximum(disc,0)))/aa
 sl=np.s_[lo[1]:hi[1],lo[0]:hi[0]]
 return sl,(disc>=0)&(root>=dep[sl]-margin)
def fullmask(x,cam,dep,margin=0.):
 m=np.zeros((W,W),bool);sl,p=mask_frame(x,cam,dep,margin);m[sl]=p;return m
def centroid(m):
 y,x=np.where(m);return np.array([x.mean()+.5,y.mean()+.5])if len(x)else None
def box(m):
 y,x=np.where(m);return np.array([x.min(),y.min(),x.max()+1,y.max()+1])if len(x)else None
def pred_loss(x,obs,depths,cams):
 l=[]
 for m,d,c in zip(obs,depths,cams):
  sl,q=mask_frame(x,c,d,0.);n=int(m.sum());p=int(q.sum());hit=int((q&m[sl]).sum());l.append((n+p-2*hit)/max(n+p,64))
 return float(np.mean(l))
def solve(obs,depths,cams,name,k):
 # Known orthographic camera provides front cue sign and initial triangulation.
 M=[];b=[];weights=[]
 for m,c in zip(obs,cams):
  center=centroid(m);R,t,s=as_camera(c)
  if m.sum()<C['min_visible_pixels']:continue
  y=np.array([(center[0]-W/2)/s,(W/2-center[1])/s])+R[:2]@t
  wt=min(float(m.sum())/max(obs[0].sum(),1),1.)**.5
  M.extend(R[:2]*wt);b.extend(y*wt);weights.append(wt)
 center=np.linalg.lstsq(np.array(M),np.array(b),rcond=None)[0]
 R,t,s=as_camera(cams[0]);bbox=box(obs[0]);assert bbox is not None
 xy=(bbox[:2]+bbox[2:])/2;cx=t[0]+(xy[0]-W/2)/s;cz=t[2]+(W/2-xy[1])/s
 rx=max((bbox[2]-bbox[0])/2/s,.0015);rz=max((bbox[3]-bbox[1])/2/s,.0015)
 # Bounds in actual source metres, derived from front extent and multiview triangulated center.
 # Center permitted to move laterally/vertically by at least 12mm, never cross the frontal anchor side.
 side=1 if cx>t[0]else -1;xl,xh=cx-max(.012,rx),cx+max(.012,rx)
 if side>0:xl=max(xl,t[0]+.001)
 else:xh=min(xh,t[0]-.001)
 zb=(cz-max(.012,rz),cz+max(.012,rz));yb=(center[1]-.04,center[1]+.04)
 bounds=[(xl,xh),yb,zb,(max(.0012,rx*.4),max(.004,rx*2.2)),(.001,.035),(max(.0012,rz*.4),max(.004,rz*2.2))]
 x0=np.clip(np.r_[center,rx,.009,rz],*[np.array(a)for a in zip(*bounds)])
 opt=C['optimization'];start=time.perf_counter()
 result=differential_evolution(lambda x:pred_loss(x,obs,depths,cams),bounds,seed=opt['seed']+k,popsize=opt['popsize'],maxiter=opt['maxiter'],polish=opt['polish'],tol=opt['tol'],x0=x0)
 return dict(name=name,x=result.x.tolist(),front_side=side,bounds=bounds,x0=x0.tolist(),initial_loss=pred_loss(x0,obs,depths,cams),final_loss=float(result.fun),nfev=result.nfev,optimization_success=bool(result.success),seconds=time.perf_counter()-start,fit_mask_pixels=[int(m.sum())for m in obs],fit_predicted_pixels=[int(fullmask(result.x,c,d).sum())for c,d in zip(cams,depths)])
def main():
 p=argparse.ArgumentParser();p.add_argument('--prepared',type=pathlib.Path,required=True);p.add_argument('--out',type=pathlib.Path,required=True);a=p.parse_args()
 if a.out.exists():raise FileExistsError(a.out)
 rec=json.loads((a.prepared/'receipt.json').read_text());assert sha(a.prepared/'coarse-context.npz')==rec['context']['coarse_hash'];co=load_context(a.prepared/'coarse-context.npz');cams=[];labs=[];deps=[];start=time.perf_counter()
 assert [v['camera']['yaw_deg'] for v in rec['views']]==[x[0]for x in C['fit_yaw_elevation']]
 for v in rec['views']:
  f=a.prepared/v['label_path'];assert sha(f)==v['label_sha'];labs.append(np.asarray(Image.open(f)));c=v['camera'];cams.append(c);d,_,_=raster(co,c);deps.append(d)
 a.out.mkdir();rows={}
 for k,(name,lab)in enumerate(C['target_semantics'].items()):
  r=solve([x==lab for x in labs],deps,cams,name,k);rows[name]=r;print(name,'loss',r['initial_loss'],r['final_loss'],'nfev',r['nfev'],'seconds',r['seconds'],flush=True)
 write(a.out/'candidates.json',{'rows':rows,'prepared_receipt_sha256':sha(a.prepared/'receipt.json'),'context_sha256':rec['context']['coarse_hash'],'seconds':time.perf_counter()-start})
 write(a.out/'freeze.json',{'files':{'candidates.json':sha(a.out/'candidates.json')},'prereg_sha256':sha(pathlib.Path(__file__).resolve().parent/'prereg.sha256'),'new_held_not_rendered':True})
 print('freeze',sha(a.out/'freeze.json'))
if __name__=='__main__':main()
