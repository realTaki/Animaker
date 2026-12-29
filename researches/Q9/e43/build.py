"""One source-qualified A/B: matched skeletal anchors, Euclidean versus surface path only."""
from pathlib import Path
import sys,json,hashlib,struct,copy,time
import numpy as np
from scipy.spatial.distance import cdist
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
D=Path(__file__).resolve().parent;C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(C/'base/qa'))
from posed_glb import PosedGLB
SRC=C/'dist/pilot/anime-pilot-quad.glb';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(SRC)=='debe36af559354a29572f48dccbe0bfddf70018e7152dc8594b22494dd884ede'
s=np.load(D/'private-source-geometry.npz');t=np.load(D/'private-source-owner-seeds.npz');P=s['P'];I=s['I'];E=t['E'];rim=s['rim'];r2p=s['raw_to_phys'];ridx=s['source_rawIDs'];si=t['source_seed_idx'];so=t['source_seed_owner'];axesdist=t['axis_owner_distance'];N=len(P)
L=np.linalg.norm(P[E[:,0]]-P[E[:,1]],axis=1);row=np.r_[E[:,0],E[:,1]];col=np.r_[E[:,1],E[:,0]];val=np.r_[L,L]
G=coo_matrix((val,(row,col)),shape=(N,N)).tocsr()
# Only donor W used by the method: exact true cuff rows. Source original arrays are read
# here to obtain the cuff slice; interior weights not accessed/evaluated by estimator.
m=PosedGLB(SRC);p=m.doc['meshes'][m.nodes[190]['mesh']]['primitives'][0];at=p['attributes'];jn=m.doc['skins'][m.nodes[190]['skin']]['joints'];by={m.nodes[k]['name']:i for i,k in enumerate(jn)};owners=np.array([by[a]for a in t['names']],int)
rawrim=np.isin(r2p,rim);ridrim=ridx[rawrim]
Jorig=m.array(at['JOINTS_0']).astype(np.uint16);Worig=m.array(at['WEIGHTS_0']).astype(np.float32)
rimJ=Jorig[ridrim];rimW=Worig[ridrim]
# Explicit 17 bone labels plus legitimate fixed rim influences; no target interior label information.
jointlist=np.unique(np.r_[owners,rimJ[rimW>0]]);jpos={int(k):i for i,k in enumerate(jointlist)}
rimfull=np.zeros((len(rim),len(jointlist)))
rpos={int(k):i for i,k in enumerate(rim)};seen=np.zeros(len(rim),bool)
for ii,rr in enumerate(np.flatnonzero(rawrim)):
 a=rpos[int(r2p[rr])];v=np.zeros(len(jointlist))
 for k,z in zip(rimJ[ii],rimW[ii]):
  if z>0:v[jpos[int(k)]]+=float(z)
 v/=v.sum()
 if seen[a]:assert np.max(abs(rimfull[a]-v))<=1e-12
 rimfull[a]=v;seen[a]=True
assert seen.all()
# Geometry-only shared nearest rim graph + smoothstep collar (0 at rim, 1 after .012m).
ridist=dijkstra(G,indices=rim,directed=False);closest=ridist.argmin(0);rmin=ridist.min(0);blend=np.clip(rmin/.012,0,1);blend=blend**2*(3-2*blend)
def distance_metric(a):
 dist=np.empty((N,17))
 for k in range(17):
  seeds=si[so==k];cost=axesdist[seeds,k]
  if a=='A':
   for st in range(0,N,512):
    dist[st:st+512,k]=(cdist(P[st:st+512],P[seeds])+cost).min(1)
  else:
   GG=coo_matrix((np.r_[val,cost],(np.r_[row,np.full(len(seeds),N)],np.r_[col,seeds])),shape=(N+1,N+1)).tocsr()
   dist[:,k]=dijkstra(GG,indices=N,directed=True)[:N]
 assert np.all(np.isfinite(dist)) and dist.min()>0
 return dist
def predict(dist):
 # Matched inverse-distance fourth power normalized, common true cuff collar, common top4.
 w=dist**-4;w/=w.sum(1,keepdims=True);full=np.zeros((N,len(jointlist)))
 for k,j in enumerate(owners):full[:,jpos[int(j)]]=w[:,k]
 full=blend[:,None]*full+(1-blend[:,None])*rimfull[closest]
 # Deterministic descending weights, stable ascending native joint identifier tie.
 order=np.argsort(-full,axis=1,kind='stable')[:,:4];weight=np.take_along_axis(full,order,1);weight/=weight.sum(1,keepdims=True)
 return jointlist[order].astype(np.uint16),weight.astype(np.float32)
def read_raw():
 b=SRC.read_bytes();n=struct.unpack_from('<I',b,12)[0];j=json.loads(b[20:20+n]);k=28+n;return j,b[k:]
def write_native(a,J,W):
 doc,oldbin=read_raw();point=doc['meshes'][doc['nodes'][190]['mesh']]['primitives'][0]
 storage=bytearray(oldbin);attrs=point['attributes'];ids=[]
 # Only after candidate predictions: original interior data is copied to preserve UNEDITED rows.
 for n,x0,new in [('JOINTS_0',Jorig,J),('WEIGHTS_0',Worig,W)]:
  x=x0.copy();x[ridx]=new[r2p];x[ridrim]=x0[ridrim] # exact raw original rim, including slot order
  storage.extend(b'\0'*(-len(storage)%4));off=len(storage);storage.extend(np.ascontiguousarray(x).tobytes())
  view=len(doc['bufferViews']);doc['bufferViews'].append({'buffer':0,'byteOffset':off,'byteLength':int(x.nbytes)})
  orig=doc['accessors'][attrs[n]];aa={**orig,'bufferView':view,'min':x.min(0).tolist(),'max':x.max(0).tolist()};aid=len(doc['accessors']);doc['accessors'].append(aa);attrs[n]=aid;ids.append(aid)
 doc['buffers'][0]['byteLength']=len(storage);js=json.dumps(doc,separators=(',',':'),ensure_ascii=False).encode();js+=b' '*(-len(js)%4);storage+=b'\0'*(-len(storage)%4)
 total=12+8+len(js)+8+len(storage);path=D/f'private-{a}.glb';path.write_bytes(struct.pack('<4sII',b'glTF',2,total)+struct.pack('<I4s',len(js),b'JSON')+js+struct.pack('<I4s',len(storage),b'BIN\0')+storage)
 q=PosedGLB(path);assert bytes(q.file.bin[:len(oldbin)])==oldbin
 JJ=q.array(ids[0]).astype(np.uint16);WW=q.array(ids[1]).astype(np.float32);other=np.ones(len(Jorig),bool);other[ridx]=False
 assert np.array_equal(JJ[other],Jorig[other]) and np.array_equal(WW[other],Worig[other])
 assert np.array_equal(JJ[ridrim],rimJ) and np.array_equal(WW[ridrim],rimW)
 # Reverse only two native attribute refs, added append-only arrays and buffer length before semantic equality.
 z=copy.deepcopy(q.doc);src,_=read_raw();z['meshes'][z['nodes'][190]['mesh']]['primitives'][0]['attributes']=copy.deepcopy(src['meshes'][src['nodes'][190]['mesh']]['primitives'][0]['attributes'])
 z['accessors']=z['accessors'][:len(src['accessors'])];z['bufferViews']=z['bufferViews'][:len(src['bufferViews'])];z['buffers']=src['buffers']
 assert z==src
 return {'native_SHA256':sha(path),'appended_accessor_ids':ids,'original_native_BIN_prefix_exact_bytes':len(oldbin),'all_original_semantic_metadata_except_two_W_J_refs_exact':True,'old_original_accessors_preserved':len(src['accessors']),'source_all_unedited_Torso_rows_exact':int(other.sum()),'source_all_exact_cuff_raw_rows':len(ridrim),'qualified_actual_nonnegative_normalized_top4_rows':N,'max_weight_sum_error':float(np.max(abs(WW[ridx].astype(float).sum(1)-1))),'actual_weight_support_max':int((WW[ridx]>0).sum(1).max()),'candidate_original_file_bytes':path.stat().st_size}
out={}
for a in 'AB':
 st=time.monotonic();dist=distance_metric(a);J,W=predict(dist);rec=write_native(a,J,W);rec.update(fit_s=time.monotonic()-st,metric='shared Euclidean seed+axis cost' if a=='A' else 'shared graph geodesic seed+axis cost',min_D_m=float(dist.min()),max_D_m=float(dist.max()),collar_physical_rows=int((rmin<.012).sum()),rim_source_exact=True)
 out[a]=rec
 np.savez_compressed(D/f'private-{a}-binding.npz',J=J,W=W)
 print(a,rec,flush=True)
(D/'build-receipt.json').write_text(json.dumps(out,indent=2)+'\n')
