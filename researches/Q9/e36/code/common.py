"""Actual selected native hair data and geometry-only physical groups. No source file distributed."""
import hashlib,json
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from posed_glb import PosedGLB
SOURCE_SHA='53c9082c92eabccdb5a6bdbb5df64cae20d81cf6116eb1b6b6c7b21467ffec93'
MATS=(8,14)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,d):Path(p).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def geom(source):
 assert sha(source)==SOURCE_SHA
 m=PosedGLB(source);parts=[];P=[];F=[];offset=0
 for n,k,name,p in m.surfaces():
  if p.get('material') not in MATS:continue
  at=p['attributes'];assert {'POSITION','JOINTS_0','WEIGHTS_0'}<=set(at) and not any(k.startswith('JOINTS_') and k!='JOINTS_0' for k in at) and not p.get('targets')
  points=m.array(at['POSITION']);faces=m.triangles(name,p)
  used,inv=np.unique(faces,return_inverse=True)
  P.append(points[used]);F.append(inv.reshape(-1,3)+offset);parts.append((n,name,p,used));offset+=len(used)
 assert len(parts)==2
 P=np.vstack(P);F=np.vstack(F);V,first,iv=np.unique(P,axis=0,return_index=True,return_inverse=True)
 G=iv[F];edge=np.vstack([G[:,[0,1]],G[:,[1,2]],G[:,[2,0]]])
 n,lab=connected_components(coo_matrix((np.ones(len(edge),'u1'),(edge[:,0],edge[:,1])),shape=(len(V),len(V))).tocsr(),directed=False)
 assert np.all(lab[G]==lab[G[:,0],None])
 size=np.bincount(lab[G[:,0]],minlength=n)
 order=sorted(range(n),key=lambda i:(-int(size[i]),float(V[lab==i,0].mean()),i));lookup=np.empty(n,int);lookup[order]=np.arange(1,n+1);owner=lookup[lab]
 skins=[m.doc['skins'][m.nodes[n]['skin']] for n,_,_,_ in parts]
 joints=np.asarray(skins[0]['joints']);ibm0=m.array(skins[0]['inverseBindMatrices'])
 assert all(np.array_equal(s['joints'],joints) and np.array_equal(m.array(s['inverseBindMatrices']),ibm0) for s in skins)
 ibm=ibm0.reshape(-1,4,4).transpose(0,2,1)
 assert len(set(joints))==len(joints)
 return m,parts,P,F,V,first,iv,owner,joints,ibm
def nearest(V,pool,Q,k):
 """Deterministic tie-breaking over all potentially tied kd neighbors, metre frame."""
 tree=cKDTree(V[pool]);d0,_=tree.query(V[Q],k=k);d0=np.asarray(d0).reshape(len(Q),k)[:,-1]
 result=np.empty((len(Q),k),int);dist=np.empty((len(Q),k))
 for ii,(q,rad) in enumerate(zip(Q,d0)):
  cs=pool[np.asarray(tree.query_ball_point(V[q],rad+1e-12),int)]
  dd=np.linalg.norm(V[cs]-V[q],axis=1)
  order=np.lexsort((cs,dd))[:k];result[ii]=cs[order];dist[ii]=dd[order]
 return result,dist
def source_weights(m,parts,joints,iv,nV,subset=None):
 """Only return the requested physical rows. Check duplicates for these rows only."""
 subset=np.arange(nV) if subset is None else np.asarray(subset)
 ix=np.full(nV,-1,int);ix[subset]=np.arange(len(subset));out=np.zeros((len(subset),len(joints)));have=np.zeros(len(subset),bool);start=0;err=0.
 for n,name,p,u in parts:
  a=p['attributes'];z=ix[iv[start:start+len(u)]];start+=len(u);sel=z>=0
  # Ignore query positions entirely if called for donors.
  j=m.array(a['JOINTS_0'])[u[sel]].astype(int);w=m.array(a['WEIGHTS_0'])[u[sel]].astype(float);assert np.all(np.isfinite(w)) and np.min(w)>=0 and np.min(w.sum(1))>0
  w/=w.sum(1,keepdims=True);dense=np.zeros((len(j),len(joints)));np.add.at(dense,(np.arange(len(j))[:,None],j),w)
  for k,row in zip(z[sel],dense):
   if have[k]:err=max(err,float(np.max(abs(row-out[k]))))
   else:out[k]=row;have[k]=True
 assert have.all() and err<=1e-8
 return out,err
def move_matrix(m,j,ibm,turn=None):
 w=m.world(turn);return np.array([w[k] for k in j])@ibm
def lbs(P,W,M):
 # per world matrix; same source bind, independent from PosedGLB._skinned
 vh=np.c_[P,np.ones(len(P))];q=np.einsum('vji,jki->vjk',vh[:,None,:]*W[:,:,None],M)
 return q.sum(1)[:,:3]
