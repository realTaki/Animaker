"""Actual native Kimi source, private original geometry and UV chart identities."""
import sys,hashlib,json
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from posed_glb import PosedGLB
SHA='27893f3d507d2bf41296ec36dff0401b69ce6458df63398bd6f84caa475f82cb'
MATERIALS=(10,17)
TARGET=64
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,d):Path(p).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def native(source):
 assert sha(source)==SHA
 m=PosedGLB(source);parts={a.name:a for a in m.parts()};raw=[];rest=[];uv=[];tri=[];off=0
 contextP=[];contextF=[];coff=0
 for n,k,name,p in m.surfaces():
  f=m.triangles(name,p);u,j=np.unique(f,return_inverse=True)
  A=p['attributes'];P=m.array(A['POSITION'])[u];Q=parts[name].points[u]
  if p.get('material') not in MATERIALS:
   contextP.append(Q);contextF.append(j.reshape(-1,3)+coff);coff+=len(u);continue
  U=m.array(A['TEXCOORD_0'])[u];raw.append(P);rest.append(Q);uv.append(U);tri.append(j.reshape(-1,3)+off);off+=len(u)
 P,Q,UV, F=np.vstack(raw),np.vstack(rest),np.vstack(uv),np.vstack(tri)
 V,ii,iv=np.unique(P,axis=0,return_index=True,return_inverse=True);Vw=Q[ii];assert np.max(abs(Q-Vw[iv]))<1e-8
 G=iv[F];es=np.vstack([G[:,[0,1]],G[:,[1,2]],G[:,[2,0]]]);nc,l=connected_components(coo_matrix((np.ones(len(es),'u1'),tuple(es.T)),shape=(len(V),len(V))).tocsr(),directed=False);sz=np.bincount(l[G[:,0]])
 order=sorted(range(nc),key=lambda k:(-int(sz[k]),float(V[l==k,0].mean()),k));lookup=np.empty(nc,int);lookup[order]=np.arange(1,nc+1);owner=lookup[l];fo=owner[G[:,0]]
 take=np.flatnonzero(fo==TARGET);TG=G[take];used=np.unique(TG);ridx=np.flatnonzero(owner[iv]==TARGET)
 ulevels=np.unique(np.round(UV[ridx,0],5));vlevels=np.unique(np.round(UV[ridx,1],5))
 rawU=np.searchsorted(ulevels,np.round(UV[ridx,0],5));rawV=np.searchsorted(vlevels,np.round(UV[ridx,1],5));rows=[]
 for r in range(len(vlevels)):
  row=[]
  for col in range(len(ulevels)):
   ids=np.unique(iv[ridx[(rawV==r)&(rawU==col)]])
   row.append(ids.tolist())
  rows.append(row)
 contextF=np.vstack(contextF);contextP=np.vstack(contextP)
 CP=np.vstack([Vw,contextP]);CF=np.vstack([G,contextF+len(Vw)]);OWN=np.r_[fo,np.zeros(len(contextF),int)]
 return m,Vw,TG,used,rows,ulevels,vlevels,CP,CF,OWN
if __name__=='__main__':
 m,Vw,TG,used,rows,ul,vl,CP,CF,OWN=native(sys.argv[1])
 print('target',len(TG),len(used),'rows',len(rows),'U',len(ul))
 print('row cell cardinalities',{str(x):sum(tuple(map(len,r))==x for r in rows)for x in set(tuple(map(len,r))for r in rows)})
 for ri,r in enumerate(rows):
  if max(map(len,r))!=1 or r[0]!=r[3]:print('non-simple',ri,[len(x)for x in r],len(set(sum(r,[]))),r[0]==r[3])
 print('face contexts',len(CF),'native clips',len(m.doc.get('animations',[])))
 # owner topology graph counts and chart rail edges
 r=np.array([[x[0]for x in row]for row in rows]) if all(len(x)==1 for row in rows for x in row)else None
 if r is not None:
  print('seam lane equality',np.all(r[:,0]==r[:,3]),'all unique3',len(np.unique(r[:,:3])),'center Y endpoints mm',Vw[r[[0,-1],:3]].mean(1)[:,1]*1000)
  E=np.unique(np.sort(np.vstack([TG[:,[0,1]],TG[:,[1,2]],TG[:,[2,0]]]),axis=1),axis=0);es=set(map(tuple,E))
  print('longitudinal tracks', [sum(tuple(sorted(a))in es for a in zip(r[:-1,i],r[1:,i]))for i in range(3)],'rings',sum(all(tuple(sorted((row[i],row[(i+1)%3])))in es for i in range(3))for row in r))
