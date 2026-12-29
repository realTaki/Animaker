"""Upstream exact DIS optical flow; guarded actual observed same-owner ray-LS adapter. Source target P/I never read."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import sys,time,json,hashlib
from pathlib import Path
from multiprocessing import Pool,set_start_method
D0=Path(__file__).resolve().parent;U=Path(sys.argv[1]);sys.path.insert(0,str(U/'scripts'));os.environ['HAIR_PROJECT']=str(D0/'fit-input')
import base,depth
from base import *
from scipy.spatial import cKDTree
Masks=np.load(R+'work/masks.npy',mmap_mode='r')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def one(k):
 cv2.setNumThreads(1);F=frames();M=np.load(depth.FL,mmap_mode='r');ys,xs=np.where(Masks[k]>0);p0=np.stack([xs,ys],1).astype('f4');N=len(p0);obs=[(k,p0,np.ones(N,bool))]
 for s in (1,-1):
  p=p0.copy();ok=np.ones(N,bool)
  for j in range(depth.N_):
   i=(k+j)%NF if s>0 else (k-j-1)%NF;f,h=(M[i,0],M[i,1])if s>0 else(M[i,1],M[i,0]);v=depth.sm(f,p);q=p+v;valid=np.isfinite(q).all(1)&(q[:,0]>=0)&(q[:,0]<=W-1)&(q[:,1]>=0)&(q[:,1]<=HH-1)
   q=np.where(valid[:,None],q,p);ix=q[:,0].round().astype(int).clip(0,W-1);iy=q[:,1].round().astype(int).clip(0,HH-1);k2=(k+s*(j+1))%NF
   ok&=valid&(Masks[k2,iy,ix]>0)&(np.linalg.norm(depth.sm(h,q)+v,axis=1)<.6);p=q
   if j%3==2:obs.append((k2,p.copy(),ok.copy()))
 # True used-ray count, not count of intermediate tracking hops.
 used=np.stack([r[2]for r in obs],1);n=used.sum(1);assert n.max()<=7
 rays=[];centers=[];A=np.zeros((N,3,3));b=np.zeros((N,3))
 for i,q,ok in obs:
  c,d=ray(q,i);A+=ok[:,None,None]*(np.eye(3)[None,:,:]-d[:,:,None]*d[:,None,:]);b+=ok[:,None]*(c-d*(d@c)[:,None]);rays.append(d);centers.append(c)
 dots=np.einsum('nia,nja->nij',np.stack(rays,1),np.stack(rays,1));validpair=used[:,:,None]&used[:,None,:];span=np.degrees(np.arccos(np.clip(np.min(np.where(validpair,dots,1),axis=(1,2)),-1,1)))
 ev=np.linalg.eigvalsh(A);cond=np.divide(ev[:,-1],ev[:,0],out=np.full(N,np.inf),where=ev[:,0]>1e-10);g=(n>=4)&(span>=8)&(cond<=2500)&(ev[:,0]>1e-10)
 ix=np.flatnonzero(g);P=np.linalg.solve(A[ix],b[ix,:,None])[...,0]
 e=np.zeros(len(P));er=np.full((len(P),len(obs)),np.nan);positive=np.isfinite(P).all(1)
 for j,(i,q,ok)in enumerate(obs):
  pred,z=proj(P,i);err=np.linalg.norm(pred-q[ix],axis=1);who=ok[ix];positive&=(~who)|((z>0)&np.isfinite(err));er[who,j]=err[who];e+=np.where(who,err,0)
 e/=n[ix];w=positive&(e<.7);ii=ix[w];errs=er[w].ravel();errs=errs[np.isfinite(errs)]
 return {'k':k,'q':p0[ii].astype('i2'),'P':P[w].astype('f4'),'e':e[w].astype('f4'),'c':np.asarray(F[k])[ys[ii],xs[ii]],'N':N,'four_rays':int((n>=4).sum()),'span_qualified':int(((n>=4)&(span>=8)).sum()),'condition_qualified':len(ix),'n':n[ii],'span':span[ii],'cond':cond[ii],'used_ray_reproj':errs}
def main():
 t=time.monotonic();workers=min(4,os.cpu_count() or 4);assert len(Masks)==192 and Masks.shape[1:]==(HH,W)
 np.lib.format.open_memmap(depth.FL,'w+','f2',(NF,2,depth.H,W,2)).flush()
 with Pool(workers)as p:p.map(depth.flow,range(NF),chunksize=4)
 s=time.monotonic()-t;print('actual exact upstream DIS wall seconds',s,flush=True);t=time.monotonic()
 with Pool(workers)as p:r=p.map(one,range(0,NF,3),chunksize=1)
 dt=time.monotonic()-t
 np.savez(R+'work/cloud.npz',k=np.concatenate([np.full(len(x['q']),x['k'])for x in r]),q=np.concatenate([x['q']for x in r]),P=np.concatenate([x['P']for x in r]),e=np.concatenate([x['e']for x in r]),c=np.concatenate([x['c']for x in r]))
 n=np.concatenate([x['n']for x in r]);span=np.concatenate([x['span']for x in r]);cond=np.concatenate([x['cond']for x in r]);e=np.concatenate([x['e']for x in r]);rr=np.concatenate([x['used_ray_reproj']for x in r])
 def stats(a):return {'count':len(a),'mean':float(a.mean()),'p95':float(np.quantile(a,.95)),'max':float(a.max()),'min':float(a.min())}if len(a)else{'count':0}
 res={'scope':'Exact upstream DIS plus explicit oracle visible mask and ray condition guards; known native camera, never source true depth or P/I. No held frames. Actual reconstruction cloud is estimated only from original captured RGB pixels and camera rays.','actual_workers':workers,'version_cv2':cv2.__version__,'frame_count':NF,'flow_file_bytes':Path(depth.FL).stat().st_size,'flow_sha':sha(depth.FL),'cloud_sha':sha(R+'work/cloud.npz'),'flow_seconds':s,'ray_seconds':dt,'initial_pixels':sum(x['N']for x in r),'at_least_four_used_rays':sum(x['four_rays']for x in r),'angular_support':sum(x['span_qualified']for x in r),'condition_support':sum(x['condition_qualified']for x in r),'accepted_points':len(n),'used_rays':stats(n),'actual_ray_angle_span_deg':stats(span),'actual_ray_matrix_condition':stats(cond),'mean_used_ray_reprojection_px':stats(e),'individual_used_ray_reprojection_px':stats(rr),'per_frame_start_and_accept':[{'packed_k':x['k'],'initial':x['N'],'accepted':len(x['q'])}for x in r]}
 (D0/'depth-receipt-private.json').write_text(json.dumps(res,indent=2,allow_nan=False)+'\n');print({k:v for k,v in res.items()if k!='per_frame_start_and_accept'},flush=True);assert len(n)>0,'no actual optical flow ray points'
if __name__=='__main__':
 set_start_method('fork');main()
