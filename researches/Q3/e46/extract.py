"""Original native four-rail chart extraction by index/UV topology only. No source centroid guide computation."""
from pathlib import Path
import hashlib,numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from posed_glb import PosedGLB
SOURCES={'Miku39s':('attribution-required-reference/Miku39s.vrm','82d72018ade9ba2dcb1628ff3c9d418648441422c5fe7e0b147b61f83d924997',(8,13)),'Kimi':('permissive-license-reference/Kimi.vrm','27893f3d507d2bf41296ec36dff0401b69ce6458df63398bd6f84caa475f82cb',(10,17))}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rings(root,name):
 source,signature,materials=SOURCES[name];p=Path(root)/source;assert sha(p)==signature;m=PosedGLB(p);parts={p.name:p for p in m.parts()};P=[];Q=[];U=[];F=[];off=0
 for n,k,nm,r in m.surfaces():
  if r.get('material')not in materials:continue
  a=r['attributes'];f=m.triangles(nm,r);u,iv=np.unique(f,return_inverse=True);pr=m.array(a['POSITION'])[u];q=parts[nm].points[u];uv=m.array(a['TEXCOORD_0'])[u];P.append(pr);Q.append(q);U.append(uv);F.append(iv.reshape(-1,3)+off);off+=len(u)
 P,Q,U,F=np.vstack(P),np.vstack(Q),np.vstack(U),np.vstack(F);V,ii,iv=np.unique(P,axis=0,return_index=True,return_inverse=True);Vw=Q[ii];twin=float(np.max(np.abs(Q-Vw[iv])));assert twin<=1e-8 and np.isfinite(Vw).all()
 G=iv[F];e=np.vstack([G[:,[0,1]],G[:,[1,2]],G[:,[2,0]]]);n,l=connected_components(coo_matrix((np.ones(len(e),'u1'),tuple(e.T)),shape=(len(V),len(V))).tocsr(),directed=False);sz=np.bincount(l[G[:,0]]);order=sorted(range(n),key=lambda k:(-int(sz[k]),float(V[l==k,0].mean()),k));cl=np.empty(n,int);cl[order]=np.arange(1,n+1);labels=cl[l];rows=[]
 for k in range(1,n+1):
  f=G[labels[G[:,0]]==k];ui=np.unique(f);ix=np.flatnonzero(labels[iv]==k)
  if not 96<=len(f)<=1000:continue
  uu=np.round(U[ix,0],5);vv=np.round(U[ix,1],5);ul,vl=np.unique(uu),np.unique(vv)
  if len(ul)!=5 or not 24<=len(vl)<=90:continue
  rr=[];ok=True
  for q in vl:
   row=[]
   for p0 in ul:
    v=np.unique(iv[ix[(vv==q)&(uu==p0)]])
    if len(v)!=1:ok=False;break
    row.append(v[0])
   if not ok:break
   rr.append(row)
  if not ok:continue
  R=np.array(rr);assert R.shape[1]==5
  if not np.all(R[:,0]==R[:,-1]):continue
  R=R[:,:-1]
  if len(np.unique(R))!=R.size or set(R.ravel())!=set(ui):continue
  edge,c=np.unique(np.sort(np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1),axis=0,return_counts=True)
  if not np.all(c==2) or len(ui)-len(edge)+len(f)!=2:continue
  E=set(map(tuple,edge))
  if any(tuple(sorted((row[j],row[(j+1)%4])))not in E for row in R for j in range(4)):continue
  if any(tuple(sorted((a,b)))not in E for j in range(4) for a,b in zip(R[:-1,j],R[1:,j])):continue
  P0=Vw[R];ends=P0[[0,-1]][:,[0,2],1].mean(1)
  if ends[0]<ends[1]:P0=P0[::-1].copy()
  rows.append({'owner':k,'T':len(f),'V':len(ui),'rings':len(R),'rails':4,'original_chart_rows':P0})
 return rows,{'physical_owners':n,'selected_hair_T':len(F),'exact_rest_twin_error_m':twin,'original_compatible_four_rail_topology':len(rows)}
