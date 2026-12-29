"""Actual source-only endpoint QEM adapted from repository Q9/e13. Both arms same legal guards."""
from pathlib import Path
import sys,json,hashlib,copy,struct,time,heapq,collections
import numpy as np
C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(C/'base/qa'))
from posed_glb import PosedGLB,KIND,WIDTH
D=Path(__file__).resolve().parent;S=C/'dist/willow/willow-wardrobe.glb';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(S)=='3a81d9959714a92691ab2fdb69aae35304d35587ec9a7019f0e108cb8414d751'
s=np.load(D/'private-source-geom.npz');P=s['P'];F=s['I'];ix=s['first'];inv=s['rawToPhysical'];F0=s['rawI'];lock=np.zeros(len(P),bool);lock[s['lock']]=True;assert lock.sum()==115
node=229;m=PosedGLB(S);p=m.doc['meshes'][m.nodes[node]['mesh']]['primitives'][0];at=p['attributes'];assert not p.get('targets') and set(at)=={'POSITION','NORMAL','JOINTS_0','WEIGHTS_0'}
J=m.array(at['JOINTS_0'])[ix].astype(int);rawW=m.array(at['WEIGHTS_0'])[ix];nj=len(m.doc['skins'][m.nodes[node]['skin']]['joints']);W=np.zeros((len(P),nj))
for k in range(J.shape[1]):np.add.at(W,(np.arange(len(P)),J[:,k]),rawW[:,k])
assert (W>=0).all()and (W.sum(1)>0).all();W/=W.sum(1,keepdims=True)
V=[P*1000]+[m.parts(only=('Bare leg r/0',),clip='Cloth turn and rest',time=x*m.clip_length('Cloth turn and rest'))[0].points[ix]*1000 for x in [.2,.4,.6]];V=np.asarray(V)
# Same source raw bind geometry, actual authored training transforms only. No held data accessed.
target=1800
E=np.unique(np.sort(np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]),axis=1),axis=0)
sourceFaces=[set(np.flatnonzero((F==i).any(1)).tolist())for i in range(len(P))]
def topo(F):
 e=np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]);ed,iv,c=np.unique(np.sort(e,axis=1),axis=0,return_inverse=True,return_counts=True);sign=np.bincount(iv,weights=np.where(e[:,0]<e[:,1],1,-1));b=ed[c==1]
 return {'V':int(len(np.unique(F))),'T':len(F),'E':len(ed),'Euler':int(len(np.unique(F))-len(ed)+len(F)),'boundary_count':len(b),'nonmanifold':int((c>2).sum()),'bad_direction':int(((c==2)&(sign!=0)).sum()),'duplicate_triangles':int(len(F)-len(np.unique(np.sort(F,axis=1),axis=0)))},b
source_topo,source_boundary=topo(F)
def quadrics():
 Q=np.zeros((len(V),len(P),4,4))
 for k,p in enumerate(V):
  tri=p[F];n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);ln=np.linalg.norm(n,axis=1);assert (ln>1e-8).all()
  n/=ln[:,None];plane=np.c_[n,-np.einsum('ij,ij->i',n,tri[:,0])]
  q=plane[:,:,None]*plane[:,None,:]
  for c in range(3):np.add.at(Q[k],F[:,c],q)
 return Q
Q0=quadrics()
def reduce(arm):
 start=time.monotonic();fl=[tuple(map(int,f))for f in F];alive=np.ones(len(P),bool);vf=[set()for _ in P]
 for fi,f in enumerate(fl):
  for i in f:vf[i].add(fi)
 Q=Q0.copy();nf=len(fl);version=np.zeros(len(P),np.int64);heap=[];hist=[];cnt=collections.Counter();eligcache={};cluster=[{i}for i in range(len(P))]
 def neigh(i):return {x for fi in vf[i] for x in fl[fi] if x!=i}
 def eligible(i,j):
  if not(alive[i]and alive[j]and not lock[i]and not lock[j]and len(vf[i]&vf[j])==2):return False
  k=tuple(sorted((i,j)))
  if k not in eligcache:eligcache[k]=bool(np.linalg.norm(V[0,i]-V[0,j])<=30 and np.abs(W[i]-W[j]).sum()<=.20)
  return eligcache[k]
 def cost(i,j):
  q=Q[:,i]+Q[:,j];x=np.concatenate([V[:,i],np.ones((len(V),1))],axis=1);v=np.einsum('ki,kij,kj->k',x,q,x)
  return float(max(0,v[0]if arm=='A'else v.mean()))
 def push(i,j):
  if eligible(i,j):
   for k,l in [(i,j),(j,i)]:heapq.heappush(heap,(cost(k,l),k,l,int(version[k]),int(version[l])))
 for i,j in E:push(int(i),int(j))
 def check(i,j,shared,affected):
  change=[];newkeys=set()
  for fi in sorted(affected-shared):
   row=fl[fi];rr=tuple(i if x==j else x for x in row);key=tuple(sorted(rr))
   if len(set(rr))!=3 or key in newkeys:return None
   newkeys.add(key);x=V[:,list(row)];old=np.cross(x[:,1]-x[:,0],x[:,2]-x[:,0]);y=V[:,list(rr)];n=np.cross(y[:,1]-y[:,0],y[:,2]-y[:,0])
   a=np.linalg.norm(old,axis=1);b=np.linalg.norm(n,axis=1)
   if np.any(a<1e-10)or np.any(b<np.maximum(1e-8,.15*a))or np.any((old*n).sum(1)/(a*b)<.85):return None
   change.append((fi,rr))
  return change
 while heap and nf>target:
  c,i,j,v1,v2=heapq.heappop(heap)
  if not eligible(i,j)or v1!=version[i]or v2!=version[j]:cnt['stale_or_guard']+=1;continue
  shared=vf[i]&vf[j];ni=neigh(i);nj=neigh(j);opp={x for fi in shared for x in fl[fi]if x not in(i,j)}
  if len(opp)!=2 or ni&nj!=opp:cnt['topological_link_reject']+=1;continue
  affected=vf[i]|vf[j];ch=check(i,j,shared,affected)
  if ch is None:cnt['same_rest_and_training_normal_area_reject']+=1;continue
  touched=ni|nj|{i,j}
  for fi in affected:
   for k in fl[fi]:vf[k].remove(fi)
  for fi in shared:fl[fi]=None
  for fi,rr in ch:
   fl[fi]=rr
   for k in rr:vf[k].add(fi)
  Q[:,i]+=Q[:,j];alive[j]=False;assert not vf[j];nf-=2;cluster[i]|=cluster[j];cluster[j]=set();touched|=neigh(i)
  for k in touched:version[k]+=1
  for k in sorted(touched):
   if alive[k]:
    for u in sorted(neigh(k)):push(k,u)
  hist.append((i,j,c))
  if len(hist)%200==0:print(arm,len(hist),'T',nf,flush=True)
 ids=np.array([k for k,f in enumerate(fl)if f is not None]);ff=np.array([fl[k]for k in ids])
 out,b=topo(ff)
 # Protect exact physical corners and all true directed boundary edges.
 assert np.array_equal(source_boundary,b) and out['Euler']==0 and out['boundary_count']==72 and out['nonmanifold']==out['bad_direction']==out['duplicate_triangles']==0
 assert np.isin(s['lock'],np.unique(ff)).all()
 # Each active original face ID gets its unchanged source ID, and broader
 # union of original native incident source faces of each collapse cluster.
 # This is conservative support, not exact geometric contact identity.
 support=[]
 for f in ff:
  c=set()
  for v in f:
   for x in cluster[v]:c|=sourceFaces[x]
  support.append(sorted(c))
 private={'source_face_ids':ids.tolist(),'physical_face_indices':ff.tolist(),'per_face_source_support':support,'source_vertex_cluster':{str(i):sorted(cluster[i])for i in np.unique(ff)},'collapse_history':hist}
 (D/f'private-{arm}-lineage.json').write_text(json.dumps(private,separators=(',',':'))+'\n')
 print(arm,'target',nf,'time',time.monotonic()-start,flush=True)
 return ff,ids,{'physical_topology':out,'target_reached':len(ff)==target,'actual_collapses':len(hist),'protected_physical_source_positions_exact':True,'original_exact_true_boundary_edges':b.tolist()==source_boundary.tolist(),'source_face_support_max':max(map(len,support)),'source_face_support_median':float(np.median(list(map(len,support)))),'same_guards_rejections':dict(cnt),'time_s':time.monotonic()-start}
def readraw():
 b=S.read_bytes();n=struct.unpack_from('<I',b,12)[0];doc=json.loads(b[20:20+n]);return doc,b[28+n:]
def raw_attr(a):
 v=m.doc['accessors'][a];return m._raw(v['bufferView'],v.get('byteOffset',0),v['count'],KIND[v['componentType']],WIDTH[v['type']])
def export(arm,ff,ids):
 doc,oldbin=readraw();buffer=bytearray(oldbin);prim=doc['meshes'][doc['nodes'][node]['mesh']]['primitives'][0]
 # Preserve original raw seam corner wherever physical corner stays, else only nonduplicate surviving source endpoints (all duplicate groups protected).
 oldraw=F0[ids];oldphys=F[ids];rr=np.where(oldphys==ff,oldraw,ix[ff]);assert np.array_equal(inv[rr],ff)
 used=np.unique(rr);mp=np.full(len(inv),-1,int);mp[used]=np.arange(len(used));newF=mp[rr].astype('<u2')
 origattrs=prim['attributes'].copy();newattrs={}
 def append(x,old=None,typ=None,component=None,target=None):
  buffer.extend(b'\0'*(-len(buffer)%4));off=len(buffer);buffer.extend(np.ascontiguousarray(x).tobytes())
  v={'buffer':0,'byteOffset':off,'byteLength':x.nbytes}
  if target:v['target']=target
  vi=len(doc['bufferViews']);doc['bufferViews'].append(v)
  a=copy.deepcopy(old)if old else{'type':typ,'componentType':component}
  a.update(bufferView=vi,count=len(x));a.pop('byteOffset',None);a.pop('sparse',None)
  x0=x.reshape(len(x),-1);a.update(min=x0.min(0).tolist(),max=x0.max(0).tolist());ai=len(doc['accessors']);doc['accessors'].append(a);return ai
 for n,a in origattrs.items():newattrs[n]=append(raw_attr(a)[used],doc['accessors'][a],target=34962)
 rawidx=newF.ravel().reshape(-1,1);newidx=append(rawidx,typ='SCALAR',component=5123,target=34963);oldidx=prim['indices'];prim['attributes']=newattrs;prim['indices']=newidx
 doc['buffers'][0]['byteLength']=len(buffer);js=json.dumps(doc,separators=(',',':'),ensure_ascii=False).encode();js+=b' '*(-len(js)%4);buffer+=b'\0'*(-len(buffer)%4);path=D/f'private-{arm}.glb';total=12+8+len(js)+8+len(buffer)
 path.write_bytes(struct.pack('<4sII',b'glTF',2,total)+struct.pack('<I4s',len(js),b'JSON')+js+struct.pack('<I4s',len(buffer),b'BIN\0')+buffer)
 g=PosedGLB(path);assert bytes(g.file.bin[:len(oldbin)])==oldbin
 for n,a in origattrs.items():
  d=g.doc['accessors'][newattrs[n]];q=g._raw(d['bufferView'],d.get('byteOffset',0),d['count'],KIND[d['componentType']],WIDTH[d['type']])
  assert np.array_equal(q,raw_attr(a)[used])
 assert np.array_equal(g.array(newidx).ravel().reshape(-1,3),newF)
 d0,_=readraw();cur=copy.deepcopy(g.doc);cur['meshes'][cur['nodes'][node]['mesh']]['primitives'][0]['attributes']=d0['meshes'][d0['nodes'][node]['mesh']]['primitives'][0]['attributes'];cur['meshes'][cur['nodes'][node]['mesh']]['primitives'][0]['indices']=oldidx;cur['accessors']=cur['accessors'][:len(d0['accessors'])];cur['bufferViews']=cur['bufferViews'][:len(d0['bufferViews'])];cur['buffers']=d0['buffers'];assert cur==d0
 np.savez_compressed(D/f'private-{arm}-native-map.npz',used_raw=used,new_raw_I=newF,physical_source_F=ff,source_face_ids=ids)
 return {'candidate_SHA256':sha(path),'actual_native_rawV':len(used),'actual_native_T':len(newF),'original_all_retained_attribute_rows_bit_equal':True,'all_original_native_BIN_prefix_bytes':len(oldbin),'original_other_mesh_rig_skin_scene_animations_exact':True,'original_raw_source_attributes':['POSITION','NORMAL','JOINTS_0','WEIGHTS_0'],'source_no_TEXCOORD_or_morph':True,'actual_native_file_bytes':path.stat().st_size}
results={}
for a in 'AB':
 ff,ids,info=reduce(a);results[a]=info
 if not info['target_reached']:
  print('GUARD LIMITED: target not forced; stop export/held',a,flush=True);(D/'build-receipt.json').write_text(json.dumps(results,indent=2)+'\n');raise SystemExit(3)
 results[a].update(export(a,ff,ids))
(D/'build-receipt.json').write_text(json.dumps(results,indent=2)+'\n')
