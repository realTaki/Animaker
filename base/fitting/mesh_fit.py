"""Generic linear Catmull-Clark map and semantic mirrored vertex controls.
The mapping propagates edit vectors onto the fixed explicit refined topology.
"""
import numpy as np
from scipy.sparse import lil_matrix

def catmull_clark_map(n,F):
 ed={};vf=[[] for _ in range(n)];ve=[[] for _ in range(n)]
 for j,f in enumerate(F):
  for i,x in enumerate(f):
   y=f[(i+1)%len(f)];k=tuple(sorted([x,y]));vf[x].append(j)
   if k not in ed:ed[k]=[];ve[x].append(k);ve[y].append(k)
   ed[k].append(j)
   if len(ed[k])>2:raise ValueError('Nonmanifold edge')
 ids={k:n+i for i,k in enumerate(ed)};nf=n+len(ed);W=lil_matrix((nf+len(F),n),dtype=float)
 def fa(row,f,w):
  for i in F[f]:W[row,i]+=w/len(F[f])
 for i,edges in enumerate(ve):
  b=[k for k in edges if len(ed[k])==1]
  if b:
   if len(b)!=2:raise ValueError('Nonmanifold boundary')
   W[i,i]=.75
   for x,y in b:W[i,x if y==i else y]+=.125
  else:
   d=len(edges);W[i,i]+=(d-3)/d
   for f in vf[i]:fa(i,f,1/(d*len(vf[i])))
   for x,y in edges:W[i,x]+=1/d**2;W[i,y]+=1/d**2
 for k,ff in ed.items():
  row=ids[k];x,y=k;W[row,x]+=1/4 if len(ff)==2 else 1/2;W[row,y]+=1/4 if len(ff)==2 else 1/2
  if len(ff)==2:
   for f in ff:fa(row,f,.25)
 for i in range(len(F)):fa(nf+i,i,1)
 FF=[]
 for j,f in enumerate(F):
  for i,x in enumerate(f):FF.append([x,ids[tuple(sorted([x,f[(i+1)%len(f)]]))],nf+j,ids[tuple(sorted([x,f[(i-1)%len(f)]]))]])
 return W.tocsr(),FF

def semantic_mirror_controls(asset,roles,stride=2):
 P=np.asarray(asset['vertices']);N=asset['mirroredAngularSlots'];free=[]
 for name in roles:
  for i in range(0,N//2+1,stride):
   for k in ([1,2] if i in [0,N//2] else [0,1,2]):free.append((name,i,k))
 G=np.zeros((len(P)*3,len(free)));fi={q:i for i,q in enumerate(free)}
 for name in roles:
  ids=asset['semanticRings'][name]
  for i in range(N):
   j=min(i,N-i);sgn=1 if i<=N//2 else -1;l=j//stride*stride;r=min(N//2,l+stride);t=(j-l)/stride
   for k in range(3):
    for n,w in [(l,1-t),(r,t)]:
     f=fi.get((name,n,k))
     if f is not None:G[ids[i]*3+k,f]+=w*(sgn if k==0 else 1)
 return G,free
