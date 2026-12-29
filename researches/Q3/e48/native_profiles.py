"""Exact actual source UV ring chart and shared native centerline arc geometry."""
from pathlib import Path
import hashlib,json,numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from posed_glb import PosedGLB
SOURCES={
 'Miry-imagine-anime':('noncommercial-reference/Miry-imagine-anime.vrm','efdfc7e11e26dbfb5ca21c6d2ffef9037a120b0f463b21b3f9cd7b7411579b23',(16,)),
 'Miku39s':('attribution-required-reference/Miku39s.vrm','82d72018ade9ba2dcb1628ff3c9d418648441422c5fe7e0b147b61f83d924997',(8,13)),
 'Kimi':('permissive-license-reference/Kimi.vrm','27893f3d507d2bf41296ec36dff0401b69ce6458df63398bd6f84caa475f82cb',(10,17))}
BIND_TOL=1e-7
class GeometryOnly(PosedGLB):
 def __init__(self,path):
  super().__init__(path);self.forbidden={v for _,_,_,p in self.surfaces() for k,v in p['attributes'].items() if k.startswith(('JOINTS_','WEIGHTS_'))}
 def array(self,i):
  assert i not in self.forbidden,'Native target weights are evaluator-only'
  return super().array(i)
 def parts(self,*a,**kw):
  raise AssertionError('No weight-dependent geometry in the observation arm')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,d):Path(p).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def rings(root,source):
 path=Path(root)/SOURCES[source][0];assert sha(path)==SOURCES[source][1]
 m=GeometryOnly(path);geo=m.world();P=[];Q=[];U=[];F=[];off=0;bindmax=0.;raw=[]
 for n,k,name,p in m.surfaces():
  if p.get('material')not in SOURCES[source][2]:continue
  a=p['attributes'];f=m.triangles(name,p);u,iv=np.unique(f,return_inverse=True);p0=m.array(a['POSITION'])[u];uv=m.array(a['TEXCOORD_0'])[u]
  node=m.nodes[n];assert 'skin' in node and not any(node.get('weights',m.doc['meshes'][node['mesh']].get('weights',[])))
  skin=m.doc['skins'][node['skin']];jb=np.array([geo[j] for j in skin['joints']])@m.array(skin['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1)
  err=float(np.max(np.abs(jb-jb[0])));assert err<=BIND_TOL;bindmax=max(bindmax,err);assert np.linalg.det(jb[0,:3,:3])>0
  q=p0@jb[0,:3,:3].T+jb[0,:3,3];raw.append({'node':int(n),'prim':name,'raw_ids':u,'offset':off,'len':len(u),'triangles':iv.reshape(-1,3)+off})
  P.append(p0);Q.append(q);U.append(uv);F.append(iv.reshape(-1,3)+off);off+=len(u)
 P,Q,U,F=np.vstack(P),np.vstack(Q),np.vstack(U),np.vstack(F)
 V,ii,inv=np.unique(P,axis=0,return_index=True,return_inverse=True);Vw=Q[ii];twin=float(np.max(np.abs(Q-Vw[inv])));assert twin<=1e-8
 G=inv[F];e=np.vstack([G[:,[0,1]],G[:,[1,2]],G[:,[2,0]]]);n,l=connected_components(coo_matrix((np.ones(len(e),'u1'),tuple(e.T)),shape=(len(V),len(V))).tocsr(),directed=False);sz=np.bincount(l[G[:,0]]);order=sorted(range(n),key=lambda k:(-int(sz[k]),float(V[l==k,0].mean()),k));cl=np.empty(n,int);cl[order]=np.arange(1,n+1);labels=cl[l]
 rows=[]
 for k in range(1,n+1):
  f=G[labels[G[:,0]]==k];ui=np.unique(f);ix=np.where(labels[inv]==k)[0]
  if not 96<=len(f)<=1000:continue
  uu=np.round(U[ix,0],5);vv=np.round(U[ix,1],5);ul,vl=np.unique(uu),np.unique(vv)
  if len(ul)not in (4,5,7,9)or not 13<=len(vl)<=90:continue
  rr=[];ok=True
  for q in vl:
   row=[]
   for p in ul:
    v=np.unique(inv[ix[(vv==q)&(uu==p)]])
    if len(v)!=1:ok=False;break
    row.append(v[0])
   if not ok:break
   rr.append(row)
  if not ok:continue
  R=np.array(rr)
  if not np.all(R[:,0]==R[:,-1]):continue
  R=R[:,:-1];k0=R.shape[1]
  if len(np.unique(R))!=R.size or set(R.ravel())!=set(ui):continue
  edge,c=np.unique(np.sort(np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1),axis=0,return_counts=True)
  if not np.all(c==2) or len(ui)-len(edge)+len(f)!=2:continue
  E=set(map(tuple,edge))
  if any(tuple(sorted((row[j],row[(j+1)%k0])))not in E for row in R for j in range(k0)):continue
  if any(tuple(sorted((a,b)))not in E for j in range(k0) for a,b in zip(R[:-1,j],R[1:,j])):continue
  pts=Vw[R];C=pts.mean(1)
  if C[0,1]<C[-1,1]:pts=pts[::-1];R=R[::-1];C=C[::-1]
  arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C,axis=0),axis=1))];L=arc[-1]
  if L<.045 or np.min(np.diff(arc))<=1e-9:continue
  rows.append({'owner':k,'T':len(f),'V':len(ui),'rings':len(R),'rails':k0,'arc_m':float(L),'t':arc/L,'pts':pts,'physical_index':R})
 assert not (set(m._cache)&m.forbidden)
 return rows,{'physical_owners':n,'native_selected_T':len(F),'shared_exact_rest_duplicate_max_m':twin,'maximum_joint_bind_difference_matrix_entries':bindmax,'topology_eligible':len(rows),'weight_accessor_reads':0}, {'m':m,'raw':raw,'Q':Q,'F':F,'face_owners':labels[G[:,0]]}
