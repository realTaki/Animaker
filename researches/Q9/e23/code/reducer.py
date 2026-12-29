"""Endpoint-QEM original guarded core adapted from Q9/e13 for independent source physical mass paths."""
import numpy as np
import heapq,collections,time
def run(P,F,U,N,W,M,lock,sal,weighted,cap):
 V=P*1000;Flist=[tuple(map(int,f))for f in F];alive=np.ones(len(P),bool);vf=[set()for _ in P];Q=np.zeros((len(P),4,4));nf=len(F)
 for fi,f in enumerate(Flist):
  for i in f:vf[i].add(fi)
  a,b,c=V[list(f)];n=np.cross(b-a,c-a);z=np.linalg.norm(n)
  if z>1e-10:
   n/=z;x=np.r_[n,-n@a];q=np.outer(x,x)
   for i in f:Q[i]+=q
 ver=np.zeros(len(P),np.int64);heap=[];cnt=collections.Counter();hist=[];cache={}
 def neigh(i):return {x for f in vf[i]for x in Flist[f]if x!=i}
 def eligible(i,j):
  if i==j or not(alive[i]and alive[j]and not lock[i]and not lock[j]and len(vf[i]&vf[j])==2):return False
  k=tuple(sorted((i,j)))
  if k not in cache:
   dot=float(N[i]@N[j]/max(np.linalg.norm(N[i])*np.linalg.norm(N[j]),1e-30))
   cache[k]=bool(np.linalg.norm(V[i]-V[j])<=30 and abs(W[i]-W[j]).sum()<=.20 and np.linalg.norm(M[:,i]-M[:,j],axis=1).max()<=.025 and max(abs(U[i]-U[j]))<=.12 and dot>=.5)
  return cache[k]
 def cost(i,j):
  q=Q[i]+Q[j];x=np.r_[V[i],1.];c=max(0.,float(x@q@x))
  if weighted:c=c*(1+sal[j])+.025*sal[j]*float(np.sum((V[i]-V[j])**2))
  return c
 def push(i,j):
  if not eligible(i,j):return
  for a,b in [(i,j),(j,i)]:heapq.heappush(heap,(cost(a,b),a,b,int(ver[a]),int(ver[b])))
 ed=np.unique(np.sort(np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]),axis=1),axis=0)
 for i,j in ed:push(int(i),int(j))
 def uv_area(ix):
  a,b,c=U[list(ix)];p=b-a;q=c-a;return p[0]*q[1]-p[1]*q[0]
 def verify(i,j,shared,affected):
  ch=[];keys=set()
  for fi in affected-shared:
   old=Flist[fi];p=V[list(old)];n0=np.cross(p[1]-p[0],p[2]-p[0]);row=tuple(i if k==j else k for k in old);key=tuple(sorted(row))
   if len(set(row))!=3 or key in keys:return None,'duplicate'
   keys.add(key);p=V[list(row)];n=np.cross(p[1]-p[0],p[2]-p[0]);a=np.linalg.norm(n0);b=np.linalg.norm(n)
   if a<1e-10 or b<max(1e-8,.15*a) or n0@n/(a*b)<.85:return None,'normal_area'
   u0=uv_area(old);u1=uv_area(row)
   if abs(u0)<1e-12 or u0*u1<=0 or abs(u1)<.05*abs(u0):return None,'UV_orientation'
   ch.append((fi,row))
  return ch,None
 t=time.monotonic()
 while heap and len(hist)<cap:
  c,i,j,v1,v2=heapq.heappop(heap)
  if v1!=ver[i]or v2!=ver[j]or not eligible(i,j):cnt['stale_guard']+=1;continue
  shared=vf[i]&vf[j];ni=neigh(i);nj=neigh(j);op={x for fi in shared for x in Flist[fi]if x not in(i,j)}
  if len(op)!=2 or ni&nj!=op:cnt['link']+=1;continue
  affected=vf[i]|vf[j];ch,rej=verify(i,j,shared,affected)
  if ch is None:cnt[rej]+=1;continue
  touch=ni|nj|{i,j}
  for fi in affected:
   for k in Flist[fi]:vf[k].remove(fi)
  for fi in shared:Flist[fi]=None
  for fi,row in ch:
   Flist[fi]=row
   for k in row:vf[k].add(fi)
  Q[i]+=Q[j];alive[j]=False;assert not vf[j];nf-=2;touch|=neigh(i)
  for k in touch:ver[k]+=1
  for k in sorted(touch):
   if alive[k]:
    for u in sorted(neigh(k)):push(k,u)
  hist.append((i,j,float(c)))
 keep=np.array([i for i,f in enumerate(Flist)if f is not None],int);out=np.array([f for f in Flist if f is not None],int);assert len(out)==len(F)-2*len(hist)
 return hist,keep,out,dict(cnt),time.monotonic()-t
def replay(F,hist,n):
 F=F.copy();ids=np.arange(len(F))
 for i,j,c in hist[:n]:
  F=np.where(F==j,i,F);ok=(F[:,0]!=F[:,1])&(F[:,1]!=F[:,2])&(F[:,0]!=F[:,2]);F=F[ok];ids=ids[ok]
 return ids,F
