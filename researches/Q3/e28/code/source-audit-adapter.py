"""Private scalar audit of actual native VRM hair. No geometry or derived images exported."""
from pathlib import Path
import os,sys,json,hashlib,collections,math,time
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
D=Path(__file__).resolve().parent;src=Path(sys.argv[1]);qa=Path(sys.argv[2]);sys.path.insert(0,str(qa))
from posed_glb import PosedGLB
cfg={'sources':{'Miry-imagine-anime':{'path':Path(os.environ['ANIMAKE_MIRY_VRM']).name,'sha256':'efdfc7e11e26dbfb5ca21c6d2ffef9037a120b0f463b21b3f9cd7b7411579b23','materials':[16]}}}
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-30)
def graph(es,n):return coo_matrix((np.ones(len(es),'u1'),(es[:,0],es[:,1])),shape=(n,n)).tocsr()
def vcomp(F,n):
 es=np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]);n1,l=connected_components(graph(es,n),directed=False);assert np.all(l[F]==l[F[:,0],None]);return n1,l
def ecomp(F):
 es=np.stack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]],1).reshape(-1,2);es.sort(1);edge,j,c=np.unique(es,axis=0,return_inverse=True,return_counts=True);owners=np.repeat(np.arange(len(F)),3);order=np.argsort(j,kind='stable');jj=j[order];oo=owners[order];pair=np.c_[oo[:-1],oo[1:]][jj[:-1]==jj[1:]]
 n,l=connected_components(graph(pair,len(F)),directed=False)
 return n,l,edge,c
def weld(P,Q,F,t):
 key=P if t==0 else np.rint(P/t);_,i,j=np.unique(key,axis=0,return_index=True,return_inverse=True);return P[i],Q[i],j[F],j
def topo(P,F):
 n,l,E,c=ecomp(F);u=np.unique(F);dup=np.any(F==np.roll(F,1,axis=1),axis=1);area=np.linalg.norm(np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]),axis=1)
 return {'T':len(F),'V':len(u),'edge_islands':n,'edge_island_sizes':sorted(np.bincount(l).tolist(),reverse=True),'boundary':int((c==1).sum()),'nonmanifold':int((c>2).sum()),'degenerate':int((dup|(area<=1e-13)).sum()),'Euler':len(u)-len(E)+len(F)}
def girlA_masks(m):
 out={}
 for n,k,name,p in m.surfaces():
  if name not in ('other/3','kemomimi/0'):continue
  assert p['material']==1
  A=p['attributes'];F=m.triangles(name,p);P=m.array(A['POSITION']);skin=m.doc['skins'][m.nodes[n]['skin']];J=np.asarray(skin['joints'])[m.array(A['JOINTS_0']).astype(int)];W=m.array(A['WEIGHTS_0'])
  u,j=np.unique(F,return_inverse=True);f=j.reshape(-1,3);_,iv=np.unique(P[u],axis=0,return_inverse=True);g=iv[f];n1,l=vcomp(g,int(iv.max()+1));size=np.bincount(l[g[:,0]]);keep=[]
  for c in range(n1):
   sel=l[iv]==c;ji=J[u[sel]];w=W[u[sel]];ww=np.bincount(ji.ravel(),w.ravel(),minlength=len(m.nodes));names=[x.get('name')for x in m.nodes];support=sum(ww[names.index(nm)] for nm in ('Hair','Head','Neck'))/ww.sum()
   if name=='other/3' and support>.90:keep.append(c)
   if name=='kemomimi/0' and size[c]==34 and support>.90:keep.append(c)
  mask=np.isin(l[g[:,0]],keep)
  assert mask.sum()==(2311 if name=='other/3'else 34),(name,size[keep])
  out[name]=mask
 return out
def selected(m,sel,spec):
 d=m.doc;parts={a.name:a for a in m.parts()};ps=[];qs=[];js=[];ws=[];fs=[];ms=[];off={};N=0
 rows=[]; special=girlA_masks(m)if spec.get('special_mask')=='GirlA'else None
 for n,k,name,p in m.surfaces():
  A=p['attributes'];F=m.triangles(name,p);u=np.unique(F);mat=p['material'];mask=special.get(name,np.zeros(len(F),bool))if special is not None else np.full(len(F),mat in sel,bool);rows.append({'primitive':name,'material_index':mat,'material_name':d['materials'][mat].get('name'),'T':len(F),'usedV':len(u),'selected_as_hair':bool(mask.any()),'selected_T':int(mask.sum())})
  if not mask.any():continue
  F=F[mask]
  skin=d['skins'][d['nodes'][n]['skin']];J=np.asarray(skin['joints'])[m.array(A['JOINTS_0']).astype(int)];W=m.array(A['WEIGHTS_0']);P=m.array(A['POSITION']);Q=parts[name].points;key=(n,A['POSITION'])
  if key not in off:off[key]=N;N+=len(P);ps.append(P);qs.append(Q);js.append(J);ws.append(W)
  else:assert np.array_equal(qs[-1],Q) and np.array_equal(js[-1],J) and np.array_equal(ws[-1],W)
  fs.append(F+off[key]);ms.extend([mat]*len(F))
 P,Q,J,W=map(np.vstack,(ps,qs,js,ws));F=np.vstack(fs);u,j=np.unique(F,return_inverse=True)
 return P[u],Q[u],j.reshape(-1,3),J[u],W[u],np.asarray(ms),rows
def census(P,Q,F):
 out={}
 for key,k in [('raw',None),('exact',0.),('grid_1um',1e-6),('grid_10um',1e-5)]:
  if k is None:V,G=P,F
  else:V,_,G,_=weld(P,Q,F,k)
  nv,cl=vcomp(G,len(V));ne,le,E,c=ecomp(G);sizes=np.bincount(cl[G[:,0]])
  out[key]={'V':len(V),'T':len(G),'vertex_masses':nv,'edge_islands':ne,'vertex_mass_T':sorted(sizes.tolist(),reverse=True),'edge_island_T':sorted(np.bincount(le).tolist(),reverse=True),'boundary_edges':int((c==1).sum()),'nonmanifold_edges':int((c>2).sum()),'degenerate_after_weld':int(np.any(G==np.roll(G,1,axis=1),axis=1).sum())}
 return out
def chainmap(points,line):
 vec=np.diff(line,axis=0);length=np.linalg.norm(vec,axis=1);assert np.all(length>1e-10)
 start=np.r_[0,np.cumsum(length)];q=points[:,None,:]-line[None,:-1,:];u=np.clip(np.einsum('nsi,si->ns',q,vec)/length**2,0,1);res=q-u[:,:,None]*vec;best=np.argmin(np.linalg.norm(res,axis=2),axis=1);t=(start[best]+u[np.arange(len(points)),best]*length[best])/start[-1];return t,unit(vec)[best]
def section(P,F,C,tangent):
 tri=P[F];d=(tri-C)@tangent;ii=np.where((d.min(1)<-1e-8)&(d.max(1)>1e-8))[0];seg=[]
 for i in ii:
  z=d[i];ps=tri[i];q=[]
  for a,b in [(0,1),(1,2),(2,0)]:
   if z[a]*z[b]<0:q.append(ps[a]+(ps[b]-ps[a])*(-z[a]/(z[b]-z[a])))
   elif abs(z[a])<=1e-12:q.append(ps[a])
  if len(q)==2:seg.append(q)
 if not seg:return None
 pts=np.asarray(seg).reshape(-1,3);_,i,j=np.unique(np.rint(pts/1e-6),axis=0,return_index=True,return_inverse=True);p=pts[i];edge=j.reshape(-1,2);n,l=connected_components(graph(edge,len(p)),directed=False);degree=np.bincount(edge.ravel(),minlength=len(p))
 if len(p)<3:return None
 s=p-C;s0=s-s.mean(0);_,_,V=np.linalg.svd(s0,full_matrices=False);width,thick=np.ptp(s@V[:2].T,axis=0)*1000
 return {'segments':len(seg),'contour_components':n,'closed_degree2_components':sum(bool(np.all(degree[l==i]==2))for i in range(n)),'major_envelope_mm':float(max(width,thick)),'minor_envelope_mm':float(min(width,thick))}
