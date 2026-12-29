"""Actual Kimi source raw/native physical cap inventory by original indexed attributes."""
import numpy as np,hashlib,json
from pathlib import Path
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from posed_glb import PosedGLB
SHA='27893f3d507d2bf41296ec36dff0401b69ce6458df63398bd6f84caa475f82cb'
TARGETS=(33,65)
HAIR_MATS=(10,17)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,d):Path(p).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def top(P,F):
 U=np.unique(F);e=np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]);E,j,c=np.unique(np.sort(e,axis=1),axis=0,return_inverse=True,return_counts=True);signed=np.bincount(j,weights=np.where(e[:,0]<e[:,1],1,-1));x=P[F];ar=np.linalg.norm(np.cross(x[:,1]-x[:,0],x[:,2]-x[:,0]),axis=1);v=float(np.einsum('ij,ij->i',x[:,0],np.cross(x[:,1],x[:,2])).sum()/6)
 return {'V':len(U),'T':len(F),'Euler':len(U)-len(E)+len(F),'boundary':int((c==1).sum()),'nonmanifold':int((c>2).sum()),'bad_winding':int(((c==2)&(signed!=0)).sum()),'duplicates':int(len(F)-len(np.unique(np.sort(F,axis=1),axis=0))),'degenerate':int((ar<1e-12).sum()),'signed_volume_mm3':v*1e9}
def quality(P,F):
 x=P[F];ar=.5*np.linalg.norm(np.cross(x[:,1]-x[:,0],x[:,2]-x[:,0]),axis=1);e2=((x[:,1]-x[:,0])**2).sum(1)+((x[:,2]-x[:,1])**2).sum(1)+((x[:,0]-x[:,2])**2).sum(1);q=4*np.sqrt(3)*ar/np.maximum(e2,1e-40)
 return {'min':float(q.min()),'median':float(np.median(q)),'poor_lt001':int((q<.01).sum()),'n':len(q)}
def source(path):
 assert sha(path)==SHA
 m=PosedGLB(path);parts={p.name:p for p in m.parts()};rows=[];raw=[];rest=[];uv=[];faces=[];off=0
 for n,k,name,p in m.surfaces():
  if p.get('material')not in HAIR_MATS:continue
  f=m.triangles(name,p);u,j=np.unique(f,return_inverse=True);a=p['attributes'];raw.append(m.array(a['POSITION'])[u]);rest.append(parts[name].points[u]);uv.append(m.array(a['TEXCOORD_0'])[u]);faces.append(j.reshape(-1,3)+off);rows.append({'node':n,'primitive':k,'name':name,'p':p,'u':u,'off':off,'count':len(u)});off+=len(u)
 P,Q,U,F=np.vstack(raw),np.vstack(rest),np.vstack(uv),np.vstack(faces);V,ii,iv=np.unique(P,axis=0,return_index=True,return_inverse=True);Vw=Q[ii];duperr=float(np.max(abs(Q-Vw[iv])));G=iv[F]
 e=np.vstack([G[:,[0,1]],G[:,[1,2]],G[:,[2,0]]]);nc,l=connected_components(coo_matrix((np.ones(len(e),'u1'),tuple(e.T)),shape=(len(V),len(V))).tocsr(),directed=False);sz=np.bincount(l[G[:,0]]);order=sorted(range(nc),key=lambda i:(-int(sz[i]),float(V[l==i,0].mean()),i));cl=np.empty(nc,int);cl[order]=np.arange(1,nc+1);lab=cl[l]
 return m,rows,P,Q,U,F,V,Vw,G,iv,lab,duperr
def chart(Vw,U,iv,owner):
 ix=np.flatnonzero(owner[iv]);ul=np.unique(np.round(U[ix,0],5));vl=np.unique(np.round(U[ix,1],5));uu=np.round(U[ix,0],5);vv=np.round(U[ix,1],5);rr=[]
 for q in vl:
  row=[]
  for p in ul:
   ids=np.unique(iv[ix[(vv==q)&(uu==p)]])
   assert len(ids)==1
   row.append(ids[0])
  rr.append(row)
 R=np.array(rr);assert np.all(R[:,0]==R[:,-1]);R=R[:,:-1];assert len(np.unique(R))==R.size and set(R.ravel())==set(np.flatnonzero(owner))
 if Vw[R[0]].mean(0)[1]<Vw[R[-1]].mean(0)[1]:R=R[::-1]
 return R
