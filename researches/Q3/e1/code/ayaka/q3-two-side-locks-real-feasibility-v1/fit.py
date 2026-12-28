"""Actual 2D observations only; B optionally opens previously solved surface-point candidate, never source XYZ."""
from pathlib import Path
import json,hashlib,time,sys
import numpy as np
from scipy.optimize import least_squares
from scipy.ndimage import distance_transform_edt,map_coordinates
from ribbon import geometry,evaluate,init,bounds,Y0,Y1
D=Path(__file__).resolve().parent;T=D.parent/'q3-targeted-side-views-real-v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ptdist2(p,v,faces):
 # Exact distance to projected triangles. Degenerate edge-on triangle falls back to edges.
 a=v[faces];u=a[:,1]-a[:,0];w=a[:,2]-a[:,0];d=p[:,None,:]-a[None,:,0];det=u[:,0]*w[:,1]-u[:,1]*w[:,0];ok=np.abs(det)>1e-10;s=np.where(ok,det,1.)
 b=(d[:,:,0]*w[:,1]-d[:,:,1]*w[:,0])/s;c=(u[:,0]*d[:,:,1]-u[:,1]*d[:,:,0])/s;inside=ok[None,:]&(b>=0)&(c>=0)&(b+c<=1)
 dist=np.full((len(p),len(faces)),np.inf)
 for i,j in [(0,1),(1,2),(2,0)]:
  u=a[:,j]-a[:,i];d=p[:,None,:]-a[None,:,i];t=np.clip((d*u).sum(2)/np.maximum((u*u).sum(1),1e-20),0,1)
  dist=np.minimum(dist,np.linalg.norm(d-t[:,:,None]*u[None,:,:],axis=2))
 dist[inside]=0
 return np.min(dist,axis=1)
def ptdist3(p,P,F):
 t=P[F];a=t[:,0];u=t[:,1]-a;v=t[:,2]-a;w=p-a
 uv=(u*v).sum(1);uu=(u*u).sum(1);vv=(v*v).sum(1);wu=(w*u).sum(1);wv=(w*v).sum(1);den=uu*vv-uv*uv
 b=(wu*vv-wv*uv)/np.maximum(den,1e-30);c=(wv*uu-wu*uv)/np.maximum(den,1e-30)
 q=a+b[:,None]*u+c[:,None]*v;dist=np.linalg.norm(q-p,axis=1);dist[(b<0)|(c<0)|(b+c>1)]=np.inf
 for i,j in [(0,1),(1,2),(2,0)]:
  a=t[:,i];u=t[:,j]-a;s=np.clip(((p-a)*u).sum(1)/np.maximum((u*u).sum(1),1e-30),0,1);q=a+s[:,None]*u;dist=np.minimum(dist,np.linalg.norm(q-p,axis=1))
 return float(dist.min())
def project(P,c):return (P@c.T)[:,:2]*[720,-720]+360
def sample_image(a,p):
 return map_coordinates(a,[p[:,1]-.5,p[:,0]-.5],order=1,mode='constant',cval=30.)
def fit_one(a,k,anchors):
 C=a[f'center{k}'];t=(C[:,1]-Y0)/(Y1-Y0);visibility=a[f'visible{k}'];cam=a['cameras'];ids=a['ids'];sp=[a[f'sample{k}-{j}']for j in range(10)]
 bg=[distance_transform_edt(i==5) for i in ids]
 dist=[distance_transform_edt(i!=k) if np.any(i==k)else np.full(i.shape,1000.)for i in ids]
 q0=init(C);lo,hi=bounds(q0);nfev=0
 # Equal fixed objective and per-view weighting; B adds only four actual surface anchors across two components.
 def fun(q):
  nonlocal nfev;nfev+=1
  P,F=geometry(q);S,cent,_,_,_=evaluate(q,t,np.linspace(-1,1,5));res=[]
  for j,m in enumerate(cam):
   uv=project(P,m)
   if len(sp[j]):
    # scaled per-view to avoid high-pixel-count dominant angular view
    res.extend((ptdist2(sp[j],uv,F)/np.sqrt(len(sp[j]))*3.0).tolist())
   good=visibility[j]
   if np.any(good):
    u=project(S[good].reshape(-1,3),m);r=sample_image(dist[j],u)
    res.extend((.35*r/np.sqrt(len(r))*3.0).tolist())
   r=sample_image(bg[j],uv)
   res.extend((np.maximum(r-1.,0)*2.0/np.sqrt(len(r))).tolist())
  # Observed spatial support is a prior, not a true centerline: modest and identical A/B.
  res.extend(((cent[:,[0,2]]-C[:,[0,2]])*1000/2.5/np.sqrt(len(C))).ravel().tolist())
  Q=q.reshape(5,4)
  res.extend((np.diff(Q[:2],n=2,axis=1).ravel()/5.).tolist())
  res.extend((np.diff(Q[2],n=2)/3.).tolist());res.extend((np.diff(Q[3],n=2)/30.).tolist());res.extend((np.diff(Q[4],n=2)/2.).tolist())
  res.extend(((Q[2]-3.)/8.).tolist());res.extend((Q[4]/5.).tolist());res.extend((np.diff(Q[3])/90.).tolist())
  if len(anchors):res.extend([1.5*ptdist3(p,P,F)*1000/.75 for p in anchors])
  return np.array(res)
 t0=time.perf_counter();fit=least_squares(fun,q0,bounds=(lo,hi),loss='soft_l1',f_scale=1.,max_nfev=45);runtime=time.perf_counter()-t0;P,F=geometry(fit.x)
 return P,F,{'component':k,'controls':fit.x.tolist(),'initControls':q0.tolist(),'fitSeconds':runtime,'optimizerNfev':fit.nfev,'trueFunctionCalls':nfev,'cost':float(fit.cost),'status':int(fit.status),'anchorCount':len(anchors)}
if __name__=='__main__':
 arm=sys.argv[1];assert arm in ['A','B'];assert not (D/f'candidate/{arm}.npz').exists()
 a=np.load(D/'train/observations.npz');markers=[]
 if arm=='B':
  targets=json.loads((T/'candidate/T.json').read_text())
  markers=[m for m in targets['accepted']if m['marker'].startswith(('C2','C3'))and Y0<=m['xyz'][1]<=Y1]
  assert len(markers)==4 and sum(m['marker'].startswith('C2')for m in markers)==2
  assert (D/'candidate/A-before-B.sha256').is_file()
  for rec in (D/'candidate/A-before-B.sha256').read_text().splitlines():
   h,f=rec.split(maxsplit=1);assert sha(D/f)==h
 out={};rep=[]
 for k in [2,3]:
  ps=[m['xyz']for m in markers if m['marker'].startswith(f'C{k}')]
  P,F,r=fit_one(a,k,np.asarray(ps,float).reshape(-1,3));out.update({f'P{k}':P,f'F{k}':F});rep.append(r);print(arm,k,'cost',r['cost'],'nfev',r['optimizerNfev'],'calls',r['trueFunctionCalls'],'sec',r['fitSeconds'],flush=True)
 np.savez_compressed(D/f'candidate/{arm}.npz',**out);(D/f'candidate/{arm}-controls.json').write_text(json.dumps(rep,indent=2))
 if arm=='A':
  names=['candidate/A.npz','candidate/A-controls.json'];(D/'candidate/A-before-B.sha256').write_text(''.join(f'{sha(D/n)}  {n}\n'for n in names))
