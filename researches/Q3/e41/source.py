"""Native Miry actual source observer; true actual 3D only in observer/evaluator, not the proposed estimator."""
import hashlib,json,numpy as np
from pathlib import Path
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from posed_glb import PosedGLB
SHA='efdfc7e11e26dbfb5ca21c6d2ffef9037a120b0f463b21b3f9cd7b7411579b23'
TARGETS=((55,56),(46,47));MATERIAL=16
S=1024
TRAIN=((0,0),(45,10),(90,0),(135,-10),(180,0),(225,10),(270,0),(315,-10),(0,25),(180,-25),(90,20),(270,-20))
HELD=((22,12),(67,-12),(112,16),(157,-16),(202,12),(247,-12),(292,16),(337,-16))
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def dump(p,d):Path(p).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def native(src):
 assert sha(src)==SHA;m=PosedGLB(src);parts={a.name:a for a in m.parts()};raw=[];rest=[];uv=[];tri=[];off=0;contextP=[];contextF=[];coff=0
 for n,k,name,p in m.surfaces():
  f=m.triangles(name,p);u,j=np.unique(f,return_inverse=True);a=p['attributes'];P=m.array(a['POSITION'])[u];Q=parts[name].points[u]
  if p.get('material')!=MATERIAL:
   contextP.append(Q);contextF.append(j.reshape(-1,3)+coff);coff+=len(u);continue
  U=m.array(a['TEXCOORD_0'])[u];raw.append(P);rest.append(Q);uv.append(U);tri.append(j.reshape(-1,3)+off);off+=len(u)
 P,Q,U,F=np.vstack(raw),np.vstack(rest),np.vstack(uv),np.vstack(tri);assert len(F)==20688
 V,ii,iv=np.unique(P,axis=0,return_index=True,return_inverse=True);Vw=Q[ii];assert np.max(abs(Q-Vw[iv]))<=1e-8
 G=iv[F];es=np.vstack([G[:,[0,1]],G[:,[1,2]],G[:,[2,0]]]);nc,l=connected_components(coo_matrix((np.ones(len(es),'u1'),tuple(es.T)),shape=(len(V),len(V))).tocsr(),directed=False);assert np.all(l[G]==l[G[:,0],None]);sz=np.bincount(l[G[:,0]]);order=sorted(range(nc),key=lambda k:(-int(sz[k]),float(V[l==k,0].mean()),k));lookup=np.empty(nc,int);lookup[order]=np.arange(1,nc+1);owner=lookup[l];fo=owner[G[:,0]];charts={}
 for k in sum((list(x)for x in TARGETS),[]):
  f=G[fo==k];u=np.unique(f);idx=np.where(owner[iv]==k)[0];uu=np.round(U[idx,0],5);vv=np.round(U[idx,1],5);ul,vl=np.unique(uu),np.unique(vv);rr=[]
  for v in vl:
   row=[]
   for p in ul:
    z=np.unique(iv[idx[(vv==v)&(uu==p)]]);assert len(z)==1;row.append(z[0])
   rr.append(row)
  R=np.asarray(rr);assert np.all(R[:,0]==R[:,-1]);R=R[:,:-1];assert len(np.unique(R))==R.size and set(R.ravel())==set(u)
  E,c=np.unique(np.sort(np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1),axis=0,return_counts=True);assert np.all(c==2) and len(u)-len(E)+len(f)==2;edges=set(map(tuple,E));M=R.shape[1]
  assert all(tuple(sorted((a,b)))in edges for j in range(M)for a,b in zip(R[:-1,j],R[1:,j]));assert all(tuple(sorted((x[j],x[(j+1)%M])))in edges for x in R for j in range(M))
  c=Vw[R].mean(1)
  if c[0,1]<c[-1,1]:R=R[::-1];c=c[::-1]
  charts[k]={'R':R,'T':len(f),'V':len(u),'side':str('left'if c[:,0].mean()<0 else'right')}
 for aa,bb in TARGETS:
  a,b=charts[aa],charts[bb];assert a['R'].shape==b['R'].shape and a['side']=='left'and b['side']=='right'
 assert [charts[k]['T']for k in (55,56,46,47)]==[220,220,248,248]
 CP=np.vstack([Vw,np.vstack(contextP)]);CF=np.vstack([G,np.vstack(contextF)+len(Vw)]);OWN=np.r_[fo,np.zeros(sum(len(f)for f in contextF),int)];assert len(OWN)==len(CF)
 center=(Vw.min(0)+Vw.max(0))/2;span=1.25*np.ptp(Vw,axis=0).max()
 return m,Vw,charts,CP,CF,OWN,center,span

def row_split(n):return [i for i in range(1,n-1)if i%4],[i for i in range(1,n-1)if not i%4]

def basis(t):
 from scipy.interpolate import BSpline
 return BSpline.design_matrix(np.asarray(t,float),[0,0,0,0,1/3,2/3,1,1,1,1],3).toarray()

def observation_matrix(cam,markers,n):
 mats=[]
 for row,marks in sorted(markers.items()):
  s=basis([row/(n-1)])[0]
  for view in sorted(map(int,marks)):
   c=cam[view]
   for axis in c.axes[:2]:mats.append(np.kron(s,axis))
 return np.array(mats).reshape(-1,18)
