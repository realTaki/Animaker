"""Actual Akane original source skin metadata + position-only grouping. Indexed author W read only on explicit subset."""
import hashlib,json,numpy as np
from pathlib import Path
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components,dijkstra
from scipy.spatial.distance import cdist
from posed_glb import PosedGLB
SOURCE_SHA='68e1b0b1393af9010762dcea2aaa037a92cc4bb6e1c501b8929e45aa99db4409'
SEED='animake-Q3-e40-split-v1'; TARGETS=(1,2)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,o):Path(p).write_text(json.dumps(o,indent=2,allow_nan=False)+'\n')
def geometry(src):
 assert sha(src)==SOURCE_SHA;m=PosedGLB(src)
 selected=[(n,name,p)for n,_,name,p in m.surfaces()if p.get('material')==1];assert len(selected)==1
 n,name,p=selected[0];assert name=='Body/1';a=p['attributes'];assert sum(x.startswith('JOINTS_')for x in a)==sum(x.startswith('WEIGHTS_')for x in a)==1
 f=m.triangles(name,p);rawids,invf=np.unique(f,return_inverse=True);F=invf.reshape(-1,3);P=m.array(a['POSITION'])[rawids];assert np.isfinite(P).all()
 V,first,iv=np.unique(P,axis=0,return_index=True,return_inverse=True);G=iv[F];assert np.array_equal(V[iv],P)
 e=np.vstack([G[:,[0,1]],G[:,[1,2]],G[:,[2,0]]]);nc,l=connected_components(coo_matrix((np.ones(len(e)),tuple(e.T)),shape=(len(V),len(V))).tocsr(),directed=False);assert np.all(l[G]==l[G[:,0],None]);sz=np.bincount(l[G[:,0]],minlength=nc);order=sorted(range(nc),key=lambda i:(-int(sz[i]),float(V[l==i,0].mean()),i));cl=np.empty(nc,int);cl[order]=np.arange(1,nc+1);owner=cl[l]
 assert nc==23 and len(F)==10945 and len(P)==7353
 s=m.doc['skins'][m.nodes[n]['skin']];joints=np.asarray(s['joints'],int);ibm=m.array(s['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1);assert len(joints)==len(set(joints))==len(ibm)==107 and np.isfinite(ibm).all();assert np.all(abs(np.linalg.det(ibm[:,:3,:3]))>1e-8)
 w0=m.nodes[n].get('weights',m.doc['meshes'][m.nodes[n]['mesh']].get('weights',[]));assert not any(w0) and len(p.get('targets',[]))==23
 assert len(m.doc.get('animations',[]))==0
 # Bind matrices are known irrespective of source query W.
 M=matrices(m,joints,ibm);assert np.max(np.ptp(M,axis=0))<1e-6
 return m,n,name,p,rawids,P,F,V,G,iv,owner,joints,ibm

def matrices(m,joints,ibm,turn=None):
 world=m.world(turn);return np.array([world[int(j)]for j in joints])@ibm

def read_rows(m,accessor,rows):
 """No decoding of non-selected W: use native GLB strided read, indexed copy of requested rows only; no sparse source."""
 a=m.doc['accessors'][accessor];assert a['type']=='VEC4' and not a.get('sparse') and not a.get('normalized') and a['componentType'] in (5123,5126);kind=np.dtype('<u2'if a['componentType']==5123 else'<f4');v=m.doc['bufferViews'][a['bufferView']];assert v.get('buffer',0)==0
 wide=4;stride=v.get('byteStride',wide*kind.itemsize);offset=a.get('byteOffset',0);assert offset+(a['count']-1)*stride+wide*kind.itemsize<=v['byteLength'];rows=np.asarray(rows,int);assert min(rows)>=0 and max(rows)<a['count']
 raw=np.ndarray((a['count'],wide),kind,m.file.bin,v.get('byteOffset',0)+offset,(stride,kind.itemsize));return raw[rows].copy()

def weight_subset(m,p,rawids,iv,subset,joints):
 subset=np.asarray(subset,int);local=np.full(iv.max()+1,-1,int);local[subset]=np.arange(len(subset));sel=local[iv]>=0;ns=local[iv[sel]];rids=rawids[sel]
 j=read_rows(m,p['attributes']['JOINTS_0'],rids).astype(int);w=read_rows(m,p['attributes']['WEIGHTS_0'],rids).astype(float);assert np.min(j)>=0 and np.max(j)<len(joints) and np.isfinite(w).all() and np.min(w)>=0 and np.min(w.sum(1))>0
 w/=w.sum(1,keepdims=True);dense=np.zeros((len(j),len(joints)));np.add.at(dense,(np.arange(len(j))[:,None],j),w);out=np.zeros((len(subset),len(joints)));have=np.zeros(len(subset),bool);err=0.
 for k,row in zip(ns,dense):
  if have[k]:err=max(err,float(np.max(abs(out[k]-row))))
  else:out[k]=row;have[k]=True
 assert have.all() and err<=1e-8
 return out,err,len(rids)

def rot(axis,deg):
 aa=np.radians(deg);c,s=np.cos(aa),np.sin(aa)
 if axis=='X':return np.array([[1,0,0],[0,c,-s],[0,s,c]])
 if axis=='Y':return np.array([[c,0,s],[0,1,0],[-s,0,c]])
 assert axis=='Z';return np.array([[c,-s,0],[s,c,0],[0,0,1]])
def pose_roster(m):
 roots=sorted(m.doc['extensions']['VRM']['secondaryAnimation']['boneGroups'][0]['bones']);names=[m.nodes[j].get('name')for j in roots];assert len(roots)==8 and set(names)=={'hair_front.001','front_.L.001','front_.R.001','back.001','back_.L.001','back_.R.001','dog_ear.L.001','dog_ear.R.001'};names=[x for x in names if not x.startswith('dog_ear')];s=[1 if i%2==0 else -1 for i in range(len(names))]
 return names,{'rest':{},'H1':{n:rot('X',17*a)for n,a in zip(names,s)},'H2':{n:rot('Y',-13*a)for n,a in zip(names,s)},'H3':{n:rot('Z',19*a)for n,a in zip(names,s)},'H4':{n:rot('X',11*a)@rot('Z',-14*a)for n,a in zip(names,s)}}
def lbs(P,W,M):
 # identical source binding, direct world position per joint weighted by actual donor/target row.
 vh=np.c_[P,np.ones(len(P))];return np.einsum('vj,jab,vb->va',W,M,vh)[:,:3]
def direct_lbs(P,W,M):
 out=np.zeros((len(P),3))
 for k,(x,w) in enumerate(zip(P,W)):
  for j in np.flatnonzero(w):out[k]+=w[j]*(M[j,:3,:3]@x+M[j,:3,3])
 return out
