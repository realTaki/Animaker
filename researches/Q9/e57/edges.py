"""Geometry and UV candidate-edge qualification; no source builder or private truth inputs."""
from collections import defaultdict,Counter
import numpy as np
def eligible(mesh,area=1e-12,uv_eps=1e-7,uv_area=1e-12):
 P=mesh['P'];T=mesh['T'];UV=mesh['UV'];M=mesh['M'];d=defaultdict(list)
 cross=np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]]);an=np.linalg.norm(cross,axis=1)
 for i,t in enumerate(T):
    for j in range(3):
       a,b=int(t[j]),int(t[(j+1)%3]);d[tuple(sorted((a,b)))].append((i,a,b))
 rows=[];stats=Counter();deg=np.flatnonzero(an<=area)
 for edge,adj in sorted(d.items()):
    if len(adj)!=2:stats['boundary'if len(adj)==1 else'nonmanifold']+=1;continue
    (i,a,b),(j,c,e)=adj
    if i==j or (a,b)!=(e,c)or len(set(T[i])|set(T[j]))!=4:stats['incompatibleWindingOrRepeatedVertices']+=1;continue
    if an[i]<=area or an[j]<=area:stats['degenerateTriangle']+=1;continue
    if M[i]!=M[j]:stats['materialBoundary']+=1;continue
    x=next(v for v in T[i]if v!=a and v!=b);y=next(v for v in T[j]if v!=a and v!=b)
    # Original positive-oriented perimeter replaces shared a→b/b→a, cycle a→y→b→x→a.
    def uv(t,v):return UV[t,np.flatnonzero(T[t]==v)[0]]
    if max(np.max(abs(uv(i,a)-uv(j,a))),np.max(abs(uv(i,b)-uv(j,b))))>uv_eps:stats['sourceUVDuplicateCornerSeam']+=1;continue
    quad=np.asarray([a,y,b,x],int);u=np.asarray([uv(i,a),uv(j,y),uv(i,b),uv(i,x)],float)
    edge_length=np.linalg.norm(np.roll(u,-1,axis=0)-u,axis=1)
    def a2(u,v):return abs(float(u[0]*v[1]-u[1]*v[0]))
    useful=bool(a2(u[2]-u[0],u[3]-u[0])>uv_area and a2(u[0]-u[2],u[1]-u[2])>uv_area and edge_length.min()>1e-9)
    rows.append((min(i,j),max(i,j),quad,u,bool(useful),np.array([a,b],int),np.array([x,y],int)))
 return rows,stats,deg
