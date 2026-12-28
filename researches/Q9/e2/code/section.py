"""Evaluation-only actual source material section/closed clipped-skin volume scaffold."""
import collections
import numpy as np
def topology(f):
 e=np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1);u,k=np.unique(e,axis=0,return_counts=True);return u,k
def section(P,F,t,sel,level):
 # Every endpoint is barycentric on a true source edge, source IDs ensure exact connectivity.
 E={};v=[];edges=[]
 for ids in F[sel[F].any(1)&(t[F].min(1)<level)&(t[F].max(1)>level)]:
  ss=[]
  for a,b in zip(ids,np.roll(ids,-1)):
   if (t[a]-level)*(t[b]-level)<0:
    i,j=sorted((int(a),int(b)));k=(i,j)
    if k not in E:E[k]=len(v);w=(level-t[i])/(t[j]-t[i]);v.append((i,j,1-w,w))
    ss.append(E[k])
  if len(ss)==2:edges.append(ss)
 g=collections.defaultdict(set)
 for a,b in edges:g[a].add(b);g[b].add(a)
 assert len(g)==len(v) and all(len(x)==2 for x in g.values()),('not closed',level,collections.Counter(map(len,g.values())))
 order=[min(g)];prev=-1
 while True:
  now=order[-1];nxt=min(g[now]-{prev}) if len(g[now]-{prev}) else -1
  if nxt==order[0]:break
  assert nxt not in order and nxt>=0;order.append(nxt);prev=now
 assert len(order)==len(g)
 return np.asarray(v,float)[order]
def points(P,refs):
 return P[refs[:,:2].astype(int)[:,0]]*refs[:,2,None]+P[refs[:,:2].astype(int)[:,1]]*refs[:,3,None]
def area(Q,n):
 return abs(float(np.sum(np.cross(Q,np.roll(Q,-1,axis=0))@n)/2))
def clip_skin(P,F,t,sel,lo,hi):
 # Fixed material interval, each clipped vertex represented by sparse weights on source triangle. No fit.
 vv=[];lookup={};faces=[]
 def add(ids,w):
  w=np.asarray(w,float);nz=np.flatnonzero(abs(w)>1e-10);key=tuple(sorted((int(ids[i]),round(float(w[i]),12)) for i in nz));v=lookup.get(key)
  if v is None:
   v=len(vv);lookup[key]=v;vv.append((ids.copy(),w.copy()))
  return v
 for ids in F[sel[F].any(1)&(t[F].max(1)>lo)&(t[F].min(1)<hi)]:
  poly=list(np.eye(3));tv=t[ids]
  for level,sign in ((lo,1),(hi,-1)):
   if not poly:break
   nxt=[]
   for a,b in zip(poly,np.roll(poly,-1,axis=0)):
    x=sign*(a@tv-level);y=sign*(b@tv-level)
    if x>=0:nxt.append(a)
    if (x>=0)!=(y>=0):nxt.append(a+(b-a)*(x/(x-y)))
   poly=nxt
  if len(poly)>=3:
   q=[add(ids,w) for w in poly];faces.extend((q[0],q[i],q[i+1]) for i in range(1,len(q)-1))
 F0=np.asarray(faces,int);V0=np.asarray([w@P[ids] for ids,w in vv]);u,ct=topology(F0);assert np.all((ct==1)|(ct==2))
 border=u[ct==1];g=collections.defaultdict(set)
 for a,b in border:g[a].add(b);g[b].add(a)
 assert all(len(x)==2 for x in g.values());loops=[];seen=set()
 for i in sorted(g):
  if i in seen:continue
  loop=[i];prev=-1;seen.add(i)
  while True:
   now=loop[-1];nxt=min(g[now]-{prev})
   if nxt==i:break
   assert nxt not in seen;seen.add(nxt);loop.append(nxt);prev=now
  loops.append(loop)
 assert len(loops)==2,(len(loops),[len(x) for x in loops])
 directed=collections.defaultdict(int)
 for f in F0:
  for a,b in zip(f,np.roll(f,-1)):directed[a,b]+=1
 ff=list(map(tuple,F0));base=len(vv)
 for k,loop in enumerate(loops):
  for a,b in zip(loop,np.roll(loop,-1)):
   if directed[a,b]:ff.append((b,a,base+k))
   else:assert directed[b,a];ff.append((a,b,base+k))
 FF=np.asarray(ff,int);e,c=topology(FF);assert np.all(c==2) and len(vv)+2-len(e)+len(FF)==2
 return np.asarray([ids for ids,w in vv]),np.asarray([w for ids,w in vv]),loops,FF
def clipped(P,contract):
 ids,w,loops,FF=contract;Q=np.einsum('nij,ni->nj',P[ids],w);return np.r_[Q,[Q[x].mean(0) for x in loops]],FF
def volume(P,F):
 c=P.mean(0);T=P[F]-c;return abs(float(np.einsum('ij,ij->i',T[:,0],np.cross(T[:,1],T[:,2])).sum()/6))
