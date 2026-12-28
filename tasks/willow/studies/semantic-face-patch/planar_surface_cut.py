"""Original triangle-local planar clipping and simple-polygon triangulation.
Coordinates are actual registered shape-plane points, not camera-driven model updates.
"""
import numpy as np
def cross(a,b):return a[0]*b[1]-a[1]*b[0]
def area(p):return .5*sum(cross(a,b)for a,b in zip(p,np.roll(p,-1,axis=0)))
def key(p):return tuple(np.round(p,7))
def clean(p):
 a=[]
 for q in p:
  if not a or np.linalg.norm(q-a[-1])>1e-8:a.append(q)
 if len(a)>1 and np.linalg.norm(a[0]-a[-1])<1e-8:a.pop()
 return np.asarray(a)
def inside(p,poly,tol=1e-8):return all(cross(b-a,p-a)>=-tol for a,b in zip(poly,np.roll(poly,-1,axis=0)))
def clip(poly, cutter):
 p=poly.copy()
 for a,b in zip(cutter,np.roll(cutter,-1,axis=0)):
  if not len(p):break
  res=[]
  for u,v in zip(p,np.roll(p,-1,axis=0)):
   d=cross(b-a,u-a);e=cross(b-a,v-a)
   if d>=-1e-9:res.append(u)
   if (d>1e-9 and e< -1e-9)or(d< -1e-9 and e>1e-9):res.append(u+(v-u)*(d/(d-e)))
  p=clean(res)
 return p
def on_segment(p,a,b,tol=1e-6):
 d=b-a;return abs(cross(d,p-a))<=tol*max(np.linalg.norm(d),1) and -tol<=np.dot(p-a,d)/np.dot(d,d)<=1+tol
def ccwpoly(p):return p if area(p)>0 else p[::-1]
def arrangement(T,Q):
 # Q is their true overlapping polygon. Only actual boundary intersections
 # split an old edge; no extended cutter line creates T-junctions.
 # T and Q both CCW. Remove segments of T in the hole; add Q interior edges
 # in reverse, cancel border segments. The remaining directed cycles are
 # exactly the retained polygon components.
 edges=[];coords={}
 def push(a,b):
  ka,kb=key(a),key(b)
  if ka==kb:return
  coords[ka]=a;coords[kb]=b;edges.append((ka,kb))
 for a,b in zip(T,np.roll(T,-1,axis=0)):
  pts={key(a):a,key(b):b}
  for z in Q:
   if on_segment(z,a,b):pts[key(z)]=z
  dv=b-a;pts=sorted(pts.values(),key=lambda p:np.dot(p-a,dv))
  for u,v in zip(pts,pts[1:]):
   if not inside((u+v)/2,Q):push(u,v)
 for a,b in zip(Q,np.roll(Q,-1,axis=0)):
  if not any(on_segment(a,u,v)and on_segment(b,u,v)for u,v in zip(T,np.roll(T,-1,axis=0))):push(b,a)
 loops=[]
 while edges:
  a,b=edges.pop();cycle=[a,b]
  while cycle[-1]!=cycle[0]:
   found=[j for j,z in enumerate(edges)if z[0]==cycle[-1]]
   if len(found)!=1:raise AssertionError(('cycle degree',found,cycle,edges))
   _,b=edges.pop(found[0]);cycle.append(b)
  p=np.array([coords[k]for k in cycle[:-1]])
  if area(p)< -1e-7:raise AssertionError('hole entirely enclosed by a single facet: unsupported')
  if len(p)>=3 and area(p)>1e-7:loops.append(p)
 return loops
def triangulate(poly):
 # Ear clipping, preserving every real boundary point including collinear
 # intersection nodes; a diagonal passing through another node is rejected.
 poly=ccwpoly(poly); ids=list(range(len(poly)));tris=[]
 while len(ids)>3:
  found=False
  for j,b in enumerate(ids):
   a=ids[j-1];c=ids[(j+1)%len(ids)];tri=poly[[a,b,c]]
   if area(tri)<=1e-8:continue
   if any(inside(poly[i],tri,1e-8)for i in ids if i not in (a,b,c)):continue
   tris.append(tri);ids.pop(j);found=True;break
  if not found:raise AssertionError(('ear clipping',poly,ids))
 if len(ids)==3:
  tri=poly[ids];assert area(tri)>1e-8;tris.append(tri)
 return tris
