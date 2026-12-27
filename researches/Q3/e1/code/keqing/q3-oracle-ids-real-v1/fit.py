"""Image-only actual visible oracle labels and anonymous baseline; no source or held IO."""
import json,time
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage
from photometry import SIZE,SC,TRAIN
from anonymous import ROWS,YS,project,A,load
D=Path(__file__).parent
LAB=[f'C{i}'for i in range(4)]
def observations():
 cams,masks=load();meta=json.loads((D/'train/cameras.json').read_text());palette=np.array(meta['paletteRGB'],np.uint8)
 labels=[]
 for i in range(len(TRAIN)):
  im=np.asarray(Image.open(D/f'train/id-{i:02}.png'));lab=np.full(im.shape[:2],-1,int)
  for j,c in enumerate(palette):
   sel=(im==c).all(2);assert not np.any(lab[sel]>=0);lab[sel]=j
  assert (lab>=0).all() and np.array_equal(lab<4,masks[i])
  labels.append(lab)
 return cams,masks,np.array(labels)
def directions(cams,views):
 W=np.array([cams[i,0,[0,2]]for i in views]);rank=int(np.linalg.matrix_rank(W)) if len(W) else 0
 cond=float(np.linalg.cond(W)) if len(W)>=2 and rank==2 else None
 return W,rank,cond
def valid_dirs(cams,views):
 w,r,c=directions(cams,views)
 return len(views)>=3 and r==2 and c<=5
def records(labels,k,r):
 return [(i,np.flatnonzero(labels[i,r]==k))for i in range(len(TRAIN)) if np.sum(labels[i,r]==k)>=3]
def within_global(P,y,cams,masks):
 for i,cam in enumerate(cams):
  x=int(np.floor(project(P,cam)[0]));lo=max(0,x-1);hi=min(SIZE,x+2)
  if x<0 or x>=SIZE or not masks[i,y,lo:hi].any():return False
 return True
def centroids(cams,masks,labels):
 points=[];trace=[]
 for k,label in enumerate(LAB):
  for r in ROWS:
   views=records(labels,k,r);raw=[]
   for i,x in views:
    median=float(np.median(x));xx=int(x[np.argmin(np.abs(x-median))]);raw.append((i,xx))
   base={'label':label,'row':r,'observedViews':[i for i,x in raw],'medianX':raw}
   if not valid_dirs(cams,[i for i,x in raw]):trace.append({**base,'status':'insufficient-observable'});continue
   def calc(rec):
    W,rank,cond=directions(cams,[i for i,x in rec]);u=np.array([(x+.5-SIZE/2)/SC for i,x in rec])
    q=np.linalg.lstsq(W,u,rcond=None)[0];err=(W@q-u)*SC;rms=float(np.sqrt(np.mean(err**2)));mx=float(np.max(np.abs(err)))
    ok=rank==2 and cond<=5 and rms<=3 and mx<=5
    return ok,q,err,rms,mx,cond
   used=raw[:];ok,q,err,rms,mx,cond=calc(used);removed=None
   if not ok and len(raw)>=5:
    n=int(np.argmax(np.abs(err)));c=raw[:n]+raw[n+1:]
    p,d,e,s,t,u=calc(c)
    if p:ok,q,err,rms,mx,cond=p,d,e,s,t,u;used=c;removed=raw[n][0]
   P=[float(q[0]),YS[r],float(q[1])]
   status='accepted' if ok and within_global(P,r,cams,masks) else ('outside-global' if ok else 'inconsistent')
   trace.append({**base,'status':status,'rmsPx':rms,'maxResidualPx':mx,'cond':cond,'usedViews':[i for i,x in used],'removedView':removed})
   if status=='accepted':points.append({'label':label,'row':r,'xyz':P,'usedViews':[i for i,x in used],'rmsPx':rms,'maxResidualPx':mx})
 return dict(labels=LAB,rootCount=4,points=points,trace=trace)
def consensus(cams,masks,labels):
 # 0.9mm world xz grid ±126mm, all rows; image-only observable strips.
 axis=np.arange(-140,141)*.0009;X,Z=np.meshgrid(axis,axis,indexing='ij');grid=np.c_[X.ravel(),Z.ravel()]
 points=[];trace=[];naxis=len(axis);n=len(grid)
 # Project xz once for horizontal cameras, exact pixel floor; y handled separately.
 xpix=np.array([np.floor(grid@cam[0,[0,2]]*SC+SIZE/2).astype(int) for cam in cams])
 safe=np.clip(xpix,0,SIZE-1);bounds=(xpix>=0)&(xpix<SIZE)
 for r in ROWS:
  # Global union mask in all observed views, allow fixed ±1 x.
  glob=np.ones(n,bool)
  for i in range(len(TRAIN)):
   m=masks[i,r];d=np.r_[False,m[:-1]]|m|np.r_[m[1:],False]
   glob &= bounds[i]&d[safe[i]]
  for k,label in enumerate(LAB):
   rec=records(labels,k,r);views=[i for i,x in rec];base={'label':label,'row':r,'observedViews':views}
   if not valid_dirs(cams,views):trace.append({**base,'status':'insufficient-observable'});continue
   votes=np.zeros(n,np.uint8);voteMasks=[]
   for i,x in rec:
    q=bounds[i]&(labels[i,r,safe[i]]==k);votes+=q.astype(np.uint8);voteMasks.append(q)
   votes[~glob]=0;needed=max(3,int(np.ceil(.75*len(views))));best=int(votes.max())
   if best<needed:trace.append({**base,'status':'weak-consensus','best':best,'needed':needed});continue
   lab,nr=ndimage.label((votes==best).reshape(naxis,naxis),structure=[[0,1,0],[1,1,1],[0,1,0]])
   parts=sorted([np.flatnonzero(lab.ravel()==j)for j in range(1,nr+1)],key=len,reverse=True)
   if len(parts)>1 and len(parts[1])>.25*len(parts[0]):
    trace.append({**base,'status':'multiple-regions','best':best,'needed':needed,'regionSizes':[len(x)for x in parts]});continue
   s=parts[0];p=grid[s];center=p.mean(0);dist=np.linalg.norm(p-center,axis=1);radius=float(dist.max())
   if radius>.012:
    trace.append({**base,'status':'broad-support','best':best,'needed':needed,'radiusMm':radius*1000,'cells':len(s)});continue
   idx=int(s[np.argmin(dist)]);agree=[i for i,q in zip(views,voteMasks) if q[idx]]
   if not valid_dirs(cams,agree):
    trace.append({**base,'status':'ill-conditioned-consensus','best':best,'needed':needed,'agreeingViews':agree});continue
   q=grid[idx];P=[float(q[0]),YS[r],float(q[1])]
   assert within_global(P,r,cams,masks)
   trace.append({**base,'status':'accepted','best':best,'needed':needed,'radiusMm':radius*1000,'cells':len(s),'agreeingViews':agree,'regionSizes':[len(x)for x in parts]})
   points.append({'label':label,'row':r,'xyz':P,'agreeingViews':agree,'radiusMm':radius*1000,'cells':len(s)})
 return dict(labels=LAB,rootCount=4,points=points,trace=trace)
if __name__=='__main__':
 cams,masks,labels=observations()
 for name,func in [('A',lambda:A(cams,masks)),('B',lambda:centroids(cams,masks,labels)),('C',lambda:consensus(cams,masks,labels))]:
  t=time.perf_counter();data=func();data['runtimeSeconds']=time.perf_counter()-t
  (D/f'candidate/{name}.json').write_text(json.dumps(data,indent=1,allow_nan=False))
  print(name,len(data['points']),data['runtimeSeconds'],flush=True)
