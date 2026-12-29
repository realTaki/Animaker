from pathlib import Path
from collections import Counter,defaultdict
import json,hashlib,sys,importlib.util
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
D=Path(__file__).resolve().parent;R=Path('ANIMAKE_LOCAL_PATHS/e97/p001');PRIOR=Path('ANIMAKE_LOCAL_PATHS/e97/p016')
sp=importlib.util.spec_from_file_location('pelvis_source',PRIOR);prior=importlib.util.module_from_spec(sp);sp.loader.exec_module(prior);s61=prior.s61
H=lambda x:hashlib.sha256(x).hexdigest();S=lambda p:H(Path(p).read_bytes());digest=lambda a:H(np.ascontiguousarray(a).tobytes())
def J(p):return json.loads(Path(p).read_text())
def dump(p,x):
 with Path(p).open('x')as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')
def cfg():return J(D/'source-config.json')
def lock(n):
 for line in (D/n).read_text().splitlines():
  h,p=line.split(maxsplit=1);assert S(D/p)==h
def source():return prior.source()
def chart(P,F,j):
 c=cfg();k=j[c['knee']][1];a=j[c['ankle']][1];hi=k+(a-k)*c['upperFractionFromKnee'];lo=k+(a-k)*c['lowerFractionFromKnee'];y=P[F].mean(1);sel=np.flatnonzero((y[:,1]>=lo)&(y[:,1]<=hi)&(y[:,0]>0));f=F[sel];v=np.unique(f);I=np.searchsorted(v,f);pairs=defaultdict(list)
 for i,t in enumerate(I):
  for a0,b0 in zip(t,np.roll(t,-1)):pairs[tuple(sorted((int(a0),int(b0))))].append((int(a0),int(b0)))
 E=np.asarray(sorted(pairs),int);adj=csr_matrix((np.ones(2*len(E)),(np.r_[E[:,0],E[:,1]],np.r_[E[:,1],E[:,0]])),shape=(len(v),len(v)))
 oriented=all(len(x)==1 or len(x)==2 and x[0]==x[1][::-1]for x in pairs.values());B=[x[0]for x in pairs.values()if len(x)==1];succ={a:b for a,b in B};pred={b:a for a,b in B};assert len(succ)==len(pred)==len(B) and set(succ)==set(pred)
 left=set(succ);loops=[]
 while left:
  a=min(left);r=[a];b=succ[a]
  while b!=a:assert b in left and b not in r;r.append(b);b=succ[b]
  left-=set(r);loops.append(np.asarray(r,int))
 loops.sort(key=lambda q:-P[v[q],1].mean())
 return {'localToPhysical':v,'sourceFaceIDs':sel,'localF':I,'localE':E,'loops':loops,'sourceEuler':len(v)-len(E)+len(I),'sourceOriented':oriented,'sourceComponents':connected_components(adj,directed=False,return_labels=False),'cutYBounds':[float(lo),float(hi)]}
def sections(P,F,yaxis):
 c=cfg();results=[];eps=c['planeEndpointWeldM']
 for y in yaxis:
  # actual isolated left leg; plane intersection edges, no new filled geometry.
  tt=F[(P[F].mean(1)[:,0]>0)&(P[F,1].min(1)<=y)&(P[F,1].max(1)>=y)]
  points={};edges=set();bad=0
  for t in tt:
   q=P[t];v=[]
   for a,b in zip(q,np.roll(q,-1,axis=0)):
    d=a[1]-y;e=b[1]-y
    if abs(d)<=1e-13:v.append(a[[0,2]])
    if d*e<0:v.append((a+(b-a)*(-d)/(e-d))[[0,2]])
   unique={tuple(np.rint(x/eps).astype(np.int64)):x for x in v}
   if len(unique)==2:
    a,b=unique.keys();edges.add(tuple(sorted((a,b))));points.update(unique)
   elif len(unique)>2:bad+=1
  adj=defaultdict(set)
  for a,b in edges:adj[a].add(b);adj[b].add(a)
  if not adj or bad or not all(len(x)==2 for x in adj.values()):
   results.append((None,{'closed':False,'actualNativeSliceBadFaceCount':bad,'edgeCount':len(edges),'boundaryDegreeCounts':dict(Counter(len(x)for x in adj.values()))}));continue
  start=min(adj);order=[start];prev=None;cur=start
  while True:
   nxt=min(adj[cur]-({prev}if prev is not None else set()))
   if nxt==start:break
   if nxt in order:break
   order.append(nxt);prev=cur;cur=nxt
  xy=np.array([points[k]for k in order]);closed=len(order)==len(adj) and len(order)>3 and nxt==start
  # Nonzero simple polygon. Segment crossings only proper nonadjacent.
  cr=lambda u,v:u[0]*v[1]-u[1]*v[0]
  crossings=0
  for i in range(len(xy)):
   a,b=xy[i],xy[(i+1)%len(xy)]
   for j in range(i+2,len(xy)):
    if i==0 and j==len(xy)-1:continue
    c0,d=xy[j],xy[(j+1)%len(xy)]
    if cr(b-a,c0-a)*cr(b-a,d-a)<-1e-20 and cr(d-c0,a-c0)*cr(d-c0,b-c0)<-1e-20:crossings+=1
  area=abs(float(np.sum(xy[:,0]*np.roll(xy[:,1],-1)-xy[:,1]*np.roll(xy[:,0],-1))*.5))
  results.append((xy,{'closed':bool(closed and area>1e-8 and crossings==0),'actualNativeSliceBadFaceCount':bad,'edgeCount':len(edges),'actualPolygonAreaM2':area,'actualProperNonAdjacentSectionCrossings':crossings}))
 return results
def cardinal(support,y,knee,ank):
 # right vectors front [1,0], side [0,-1]; source columns actual yaw0 and90
 rx=(support[0,1]-support[0,0])/2;cx=support[0].mean();zlo=-support[1,1];zhi=-support[1,0];bone=ank+(knee-ank)*(y-ank[1])/(knee[1]-ank[1]);return [cx-bone[0],rx,zhi-bone[2],bone[2]-zlo],bone
def sample_ellipse(par,bone,a):
 dx,rx,rf,rb=par;s=np.sin(a);f=np.cos(a);return np.stack([bone[0]+dx+s*rx,bone[2]+f*np.where(f>0,rf,rb)],axis=-1)
