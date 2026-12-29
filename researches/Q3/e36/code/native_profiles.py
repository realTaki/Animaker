"""Exact actual source UV ring chart and shared native centerline arc geometry."""
from pathlib import Path
import hashlib,json,numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from posed_glb import PosedGLB
SOURCES={
 'Pee-AvatarSample-A':('attribution-required-reference/Pee-AvatarSample-A.vrm','8fa54b3a91843e6d6085021acbd65ce0c2dd4b73598ed24af12357b436faf2fc',(11,12,13,14)),
 'Bunny-Motherpecker':('attribution-required-reference/Bunny-Motherpecker.vrm','53c9082c92eabccdb5a6bdbb5df64cae20d81cf6116eb1b6b6c7b21467ffec93',(8,14)),
 'Kimi':('permissive-license-reference/Kimi.vrm','27893f3d507d2bf41296ec36dff0401b69ce6458df63398bd6f84caa475f82cb',(10,17)),
 'Akari-Kira':('permissive-license-reference/Akari-Kira.vrm','a1e886307bcaa2753e0e2377eb06c7eeedf47a01a2d4198b25a098695e69c27c',(8,17))}
EXCLUDE={'Kimi':{59,60,62,64,76,78},'Akari-Kira':{9,13}}
FRACTIONS=np.array([0,.16,.34,.58,.82,1])
GRID=np.linspace(0,1,201)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,d):Path(p).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def rings(root,source):
 path=Path(root)/SOURCES[source][0];assert sha(path)==SOURCES[source][1]
 m=PosedGLB(path);parts={p.name:p for p in m.parts()};P=[];Q=[];U=[];F=[];off=0
 for n,k,name,p in m.surfaces():
  if p.get('material')not in SOURCES[source][2]:continue
  a=p['attributes'];f=m.triangles(name,p);u,iv=np.unique(f,return_inverse=True);p0=m.array(a['POSITION'])[u];q=parts[name].points[u];uv=m.array(a['TEXCOORD_0'])[u]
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
 return rows,{'physical_owners':n,'native_selected_T':len(F),'shared_exact_rest_duplicate_max_m':twin,'topology_eligible':len(rows)}
def widths(r,idx):
 p=r['pts'][np.asarray(idx,int)]
 return np.max(np.linalg.norm(p[:,:,None,:]-p[:,None,:,:],axis=-1),axis=(1,2))*1000
def root_label(x):
 return 'point'if x<=.08 else 'flared'if x>=.25 else'intermediate'
def peak_label(t):
 return 'early'if t<.40 else'late'if t>.60 else'mid'
def info(r):
 return {k:r[k]for k in ('owner','T','V','rings','rails','arc_m')}
