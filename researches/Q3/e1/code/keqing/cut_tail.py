"""Private actual-source tail subset selection by explicit geometric cut.
No source positions/triangles are shared with candidate solver.
"""
from pathlib import Path
import numpy as np,json
from collections import Counter,defaultdict
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
D=Path(__file__).parent;A=np.load(D/'private-hair-components.npz');V=A['V'];F=A['F'];lab=A['labels'];F=F[lab[F[:,0]]==0]
# Select positive x tail below jaw-level cut; no hidden model shape fitting.
planeZ=1.34;planeX=0
def clip(poly,k,value,sense):
 out=[]
 for a,b in zip(poly,np.roll(poly,-1,axis=0)):
  da=(a[k]-value)*sense;db=(b[k]-value)*sense
  if da>=0:out.append(a)
  if (da<0 and db>0)or(da>0 and db<0):
   t=da/(da-db);m=a+t*(b-a);m[k]=value;out.append(m)
 return np.asarray(out)
P=[];G=[];keys={}
def add(p):
 k=tuple(np.round(p,10))
 if k not in keys:keys[k]=len(P);P.append(p.copy())
 return keys[k]
for t in F:
 p=clip(V[t],2,planeZ,-1)
 if len(p)<3:continue
 p=clip(p,0,planeX,1)
 if len(p)<3:continue
 for j in range(1,len(p)-1):
  a,b,c=p[[0,j,j+1]]
  if np.linalg.norm(np.cross(b-a,c-a))<1e-11:continue
  ids=[add(u)for u in [a,b,c]]
  if len(set(ids))==3:G.append(ids)
P=np.asarray(P);G=np.asarray(G)
edges=np.concatenate([G[:,[0,1]],G[:,[1,2]],G[:,[2,0]]]);adj=coo_matrix((np.ones(len(edges)),(edges[:,0],edges[:,1])),shape=(len(P),len(P))).tocsr();n,l=connected_components(adj,directed=False)
sizes=[]
for c in range(n):
 g=G[l[G[:,0]]==c];ids=np.unique(g);v=P[ids];e=Counter(tuple(sorted([a,b]))for t in g for a,b in zip(t,np.roll(t,-1)));border=[q for q,k in e.items()if k==1];D0=defaultdict(set)
 for a,b in border:D0[a].add(b);D0[b].add(a)
 seen=set();bc=0;bd=[]
 for a in D0:
  if a in seen:continue
  bc+=1;q=[a];seen.add(a);k=0
  while q:
   p=q.pop();k+=1
   for w in D0[p]:
    if w not in seen:q.append(w);seen.add(w)
  bd.append(k)
 rec=dict(component=int(c),V=len(ids),T=len(g),bounds=[v.min(0).tolist(),v.max(0).tolist()],edge=len(e),openEdges=len(border),openComponents=bc,openComponentV=bd,nonmanifold=sum(k>2 for k in e.values()),boundaryDegrees={str(k):int(j)for k,j in Counter(len(w)for w in D0.values()).items()},Euler=len(ids)-len(e)+len(g));sizes.append(rec)
 print(rec)
best=min(sizes,key=lambda x:x['bounds'][0][2]);g=G[l[G[:,0]]==best['component']];ids=np.unique(g);loc=np.full(len(P),-1);loc[ids]=np.arange(len(ids));v=P[ids];f=loc[g]
np.savez_compressed(D/'private-tail-source.npz',V=v,F=f)
json.dump(dict(scope='actual primary connected hair material, explicit positive-x world cut z<=1.34, choose largest lower extent, exact-position diagnostic at cut 1e-10; no candidate use',components=sizes,selected=best),open(D/'tail-source-topology.json','w'),indent=1)
