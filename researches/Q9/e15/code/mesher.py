"""2D constrained chart construction using only the supplied actual boundary."""
from pathlib import Path
import os
import numpy as np,json,time,hashlib,ast
D=Path(__file__).parent;uv=np.load(D/'interface.npz')['boundaryUV'];M=len(uv);assert M==96
def cross(a,b):return a[...,0]*b[...,1]-a[...,1]*b[...,0]
# reuse the original independently tested simple-polygon ear clip without loading donor geometry.
s=ast.parse((Path(os.environ['ANIMAKE_HEAD_OPT_HELPERS']).resolve(strict=True)/'opt_head.py').read_text());f=[q for q in s.body if isinstance(q,ast.FunctionDef)and q.name=='ear_clip'];exec(compile(ast.Module(body=f,type_ignores=[]),'earclip','exec'))
def inside(points):
 a=uv;b=np.roll(uv,-1,axis=0);p=np.asarray(points)
 hit=(a[None,:,1]>p[:,None,1])!=(b[None,:,1]>p[:,None,1]);x=a[:,0]+(p[:,None,1]-a[:,1])*(b[:,0]-a[:,0])/np.where(abs(b[:,1]-a[:,1])>1e-20,b[:,1]-a[:,1],1e-20)
 return (hit&(p[:,None,0]<x)).sum(1)%2==1
def boundary_dist(points):
 a=uv;b=np.roll(uv,-1,axis=0);v=b-a;d=np.asarray(points)[:,None]-a;u=np.clip((d*v).sum(2)/(v*v).sum(1),0,1);return np.linalg.norm(d-u[:,:,None]*v,axis=2).min(1)
def oriented(t,P):
 t=np.array(t,int);a=P[t];return t if cross(a[1]-a[0],a[2]-a[0])>0 else t[[0,2,1]]
def seed_triangles():
 area=cross(uv,np.roll(uv,-1,axis=0)).sum()/2;sgn=np.sign(area);F=ear_clip(np.arange(M).tolist(),uv,sgn)
 assert F is not None and len(F)==M-2,'native boundary chart not simple ear-clippable'
 return np.array([oriented(t,uv)for t in F],int)
def split(P,F,p):
 T=P[F];a,b,c=T[:,0],T[:,1],T[:,2];u=b-a;v=c-a;q=p-a;de=cross(u,v)
 s=cross(q,v)/de;w=cross(u,q)/de;j=np.flatnonzero((s>1e-8)&(w>1e-8)&(s+w<1-1e-8))
 if len(j)!=1:return P,F,False
 j=int(j[0]);i,k,l=F[j];n=len(P);P=np.vstack([P,p]);F=np.vstack([np.delete(F,j,axis=0),[i,k,n],[k,l,n],[l,i,n]])
 return P,F,True
def quality(P,t):
 q=P[t];e=np.roll(q,-1,axis=0)-q;A=abs(cross(e[0],-e[2]));return A/(np.sum(e*e)+1e-30)
def opposite(a,b,c,d,P):
 return cross(P[b]-P[a],P[c]-P[a])*cross(P[b]-P[a],P[d]-P[a])<-1e-12
def improve(P,T):
 T=T.copy();total=0
 for pass0 in range(40):
  E={}
  for i,f in enumerate(T):
   for a,b in zip(f,np.roll(f,-1)):E.setdefault(tuple(sorted((int(a),int(b)))),[]).append(i)
  used=set();n=0
  for (a,b),ij in E.items():
   if len(ij)!=2 or ij[0]in used or ij[1]in used:continue
   i,j=ij;c=next(int(v)for v in T[i]if v not in [a,b]);d=next(int(v)for v in T[j]if v not in [a,b])
   if c==d or not opposite(a,b,c,d,P)or not opposite(c,d,a,b,P):continue
   u=oriented([c,d,a],P);v=oriented([d,c,b],P)
   if min(quality(P,u),quality(P,v))>min(quality(P,T[i]),quality(P,T[j]))+1e-8:
    T[i]=u;T[j]=v;used|={i,j};n+=1
  total+=n
  if n==0:break
 return T,total
def grid(step,offset,margin):
 lo=uv.min(0);hi=uv.max(0);x,y=np.meshgrid(np.arange(lo[0]+offset,hi[0],step),np.arange(lo[1]+offset,hi[1],step));q=np.c_[x.ravel(),y.ravel()];q=q[inside(q)];return q[boundary_dist(q)>margin]
def make(low):
 st=time.monotonic();P=uv.copy();F=seed_triangles()
 if low:
  pool=grid(2.5,.7,2.);mind=boundary_dist(pool)
  while len(P)<M+52 and len(pool):
   j=int(np.argmax(mind));p=pool[j];pool=np.delete(pool,j,axis=0);mind=np.delete(mind,j)
   old=len(P);P,F,ok=split(P,F,p)
   if ok:mind=np.minimum(mind,np.linalg.norm(pool-p,axis=1))
  assert len(P)==M+52
 else:
  for p in grid(4.5,1.3,1.1):P,F,_=split(P,F,p)
 assert np.array_equal(P[:M],uv)
 F,num=improve(P,F)
 ed={}
 for t in F:
  for a,b in zip(t,np.roll(t,-1)):ed[tuple(sorted((int(a),int(b))))]=ed.get(tuple(sorted((int(a),int(b)))),0)+1
 bound={e for e,n in ed.items()if n==1};expected={tuple(sorted((i,(i+1)%M)))for i in range(M)}
 assert bound==expected and max(ed.values())==2 and len(P)-len(ed)+len(F)==1
 a=P[F];ar=cross(a[:,1]-a[:,0],a[:,2]-a[:,0]);assert ar.min()>1e-9 and len(F)==2*len(P)-M-2
 rec={'V':len(P),'T':len(F),'boundary':M,'minDoubleAreaPx2':float(ar.min()),'minTriangleQuality':float(min(quality(P,t)for t in F)),'flipCount':num,'elapsedSec':time.monotonic()-st}
 return P,F,rec
out={}
for k,low in [('low',True),('dense',False)]:
 p,f,r=make(low);np.savez(D/f'{k}-chart.npz',UV=p,I=f)
 r['SHA']=hashlib.sha256((D/f'{k}-chart.npz').read_bytes()).hexdigest();out[k]=r;print(k,r,flush=True)
assert out['low']['T']==198 and out['dense']['T']>1200
(D/'chart-receipt.json').write_text(json.dumps(out,indent=2)+'\n')
