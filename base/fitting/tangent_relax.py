"""Surface-constrained tangent relaxation for arbitrary indexed triangles.

No image or camera dependencies. Semantic and silhouette anchor locks are
supplied by the caller. The original physical surface is the projection
target to avoid ordinary Laplacian shrinkage. Reject flipped/degenerate trials.
"""
from collections import Counter
import numpy as np
from scipy.spatial import cKDTree

def connectivity(V,F):
 neighbors=[set() for _ in V];vf=[[] for _ in V];edges=Counter()
 for j,f in enumerate(F):
  for k,x in enumerate(f):
   y=f[(k+1)%3];neighbors[x].add(y);neighbors[y].add(x);vf[x].append(j);edges[tuple(sorted((x,y)))]+=1
 return neighbors,vf,edges

def normals(V,F):
 T=V[F];C=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]);A=np.linalg.norm(C,axis=1)
 vn=np.zeros_like(V)
 for k in range(3):np.add.at(vn,F[:,k],C)
 vn/=np.maximum(1e-15,np.linalg.norm(vn,axis=1,keepdims=True));fn=C/np.maximum(1e-15,A[:,None]);return vn,fn,A*.5

def quality(V,F,old=None):
 vn,fn,area=normals(V,F);T=V[F];L=np.stack([np.linalg.norm(T[:,(k+1)%3]-T[:,(k+2)%3],axis=1) for k in range(3)],axis=1)
 A=[]
 for k in range(3):
  x,y,z=L[:,k],L[:,(k+1)%3],L[:,(k+2)%3]
  A.append(np.rad2deg(np.arccos(np.clip((y*y+z*z-x*x)/np.maximum(2*y*z,1e-14),-1,1))))
 amin=np.min(A,axis=0);ar=np.max(L,axis=1)/np.maximum(np.min(L,axis=1),1e-14)
 return {'triangle_count':len(F),'degenerate_count':int(np.count_nonzero(area<1e-10)),'area_cv':float(area.std()/area.mean()),'area_p5':float(np.quantile(area,.05)),'min_angle_p5':float(np.quantile(amin,.05)),'min_angle_median':float(np.median(amin)),'min_angle_lt10_count':int(np.count_nonzero(amin<10)),'aspect_p95':float(np.quantile(ar,.95)),'zero_vertex_normals':int(np.count_nonzero(np.linalg.norm(vn,axis=1)<.5)),'flipped_vs_original':int(np.count_nonzero(np.sum(fn*old,axis=1)<0)) if old is not None else 0}

def closest_triangle(p,T):
 A,B,C=T[:,0],T[:,1],T[:,2];ab=B-A;ac=C-A;d=p-A
 aa=np.sum(ab*ab,axis=1);bb=np.sum(ab*ac,axis=1);cc=np.sum(ac*ac,axis=1);da=np.sum(d*ab,axis=1);db=np.sum(d*ac,axis=1);den=aa*cc-bb*bb
 ok=abs(den)>1e-16;u=np.zeros(len(T));v=np.zeros(len(T));u[ok]=(cc[ok]*da[ok]-bb[ok]*db[ok])/den[ok];v[ok]=(aa[ok]*db[ok]-bb[ok]*da[ok])/den[ok]
 pts=A+u[:,None]*ab+v[:,None]*ac;ds=np.sum((pts-p)**2,axis=1);ds[(~ok)|(u<0)|(v<0)|(u+v>1)]=np.inf
 P=[pts];D=[ds]
 for x,y in [(A,B),(B,C),(C,A)]:
  q=y-x;k=np.sum((p-x)*q,axis=1)/np.maximum(np.sum(q*q,axis=1),1e-15);V=x+np.clip(k,0,1)[:,None]*q;P.append(V);D.append(np.sum((V-p)**2,axis=1))
 return np.concatenate(P)[np.argmin(np.concatenate(D))]

def tangent_relax(V,F,locked,iterations=2,step=.28,curvature_limit=.28):
 V=np.asarray(V,float);F=np.asarray(F,int);adj,vf,E=connectivity(V,F)
 if max(E.values(),default=0)>2:raise ValueError('nonmanifold input')
 locked=np.array(locked,bool).copy()
 for e,k in E.items():
  if k==1:locked[list(e)]=True
 vn,fn,A=normals(V,F)
 for i,n in enumerate(adj):
  if not n:locked[i]=True;continue
  if min(vn[list(n)]@vn[i])<1-curvature_limit:locked[i]=True
 tri=V[F];tree=cKDTree(V);new=V.copy();history=[]
 # Preserve the precise reference surface using its actual triangular mesh.
 for it in range(iterations):
  vn,_,_=normals(new,F);target=new.copy()
  for i,n in enumerate(adj):
   if locked[i]:continue
   nb=new[list(n)];delta=nb.mean(0)-new[i];d=delta-vn[i]*np.dot(delta,vn[i])
   mx=.27*np.mean(np.linalg.norm(nb-new[i],axis=1));mag=np.linalg.norm(d)
   if mag<1e-10:continue
   p=new[i]+min(step,mx/mag)*d
   _,ids=tree.query(p,k=min(9,len(V)));ff=sorted({j for k in np.atleast_1d(ids) for j in vf[k]})
   if not ff:continue
   q=closest_triangle(p,tri[ff]);target[i]=q
  # Explicitly check normals/degeneracy before accepting an iteration.
  stats=quality(target,F,fn)
  if stats['flipped_vs_original'] or stats['degenerate_count']>quality(V,F)['degenerate_count']:
   history.append({'iteration':it,'accepted':False,'reason':'triangle flip or new degeneracy','metrics':stats});break
  new=target;history.append({'iteration':it,'accepted':True,'metrics':stats})
 assert np.max(abs(new[locked]-V[locked]),initial=0)==0
 return new,locked,{'before':quality(V,F),'after':quality(new,F,fn),'iterations':history,'locked_vertices':int(locked.sum()),'boundary_edges':sum(x==1 for x in E.values()),'nonmanifold_edges':sum(x>2 for x in E.values()),'max_shift_H':float(np.linalg.norm(new-V,axis=1).max())}
