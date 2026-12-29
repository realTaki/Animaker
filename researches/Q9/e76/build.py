"""Same endpoint-QEM, only cost ranking differs. Source train geometry only until both reductions frozen."""
from source import *
import hashlib,heapq,time,copy,struct
def lock(n):
 for l in (D/n).read_text().splitlines():
  h,p=l.split(maxsplit=1);assert S(D/p)==h
C=cfg();q=C['guards'];L0=J(D/'qualification.json');Q1=J(D/'qualification-untextured.json')
def reduce(arm,s):
 t0=time.perf_counter();P=s['P'];F=s['F'];L=s['lock'];W=s['W'];M=s['trainMorphP'];V=np.concatenate([P[None],s['dev']],axis=0)*1000
 Q=np.zeros((4,len(P),4,4));Tri=V[:,F]
 n=np.cross(Tri[:,:,1]-Tri[:,:,0],Tri[:,:,2]-Tri[:,:,0]);length=np.linalg.norm(n,axis=2);assert np.all(length>1e-6)
 n/=length[:,:,None];plane=np.concatenate([n,-np.einsum('kfj,kfj->kf',n,Tri[:,:,0])[:,:,None]],axis=2)
 qp=plane[:,:,:,None]*plane[:,:,None,:]
 for k in range(4):
  for j in range(3):np.add.at(Q[k],F[:,j],qp[k])
 fl=[tuple(map(int,f))for f in F];alive=np.ones(len(P),bool);vf=[set()for _ in P]
 for f,row in enumerate(fl):
  for i in row:vf[i].add(f)
 orig_faces=[set(x)for x in vf];cluster=[{i}for i in range(len(P))]
 ver=np.zeros(len(P),np.int64);cache={};heap=[];cnt=Counter();hist=[];nf=len(F);target=C['targetTriangles']
 def neigh(i):return {x for f in vf[i]for x in fl[f]if x!=i}
 def eligible(i,j):
  if not(alive[i]and alive[j]and not L[i]and not L[j]and len(vf[i]&vf[j])==2):return False
  k=(min(i,j),max(i,j))
  if k not in cache:
   cache[k]=bool(np.linalg.norm(V[0,i]-V[0,j])<=q['maxRestEndpointDistanceMm']and np.abs(W[i]-W[j]).sum()<=q['maxWeightL1']and np.linalg.norm(M[:,i]-M[:,j],axis=1).max()*1000<=q['maxTrainingMorphDeltaDifferenceMm'])
  return cache[k]
 def cost(i,j):
  qq=Q[:,i]+Q[:,j];x=np.column_stack((V[:,i],np.ones(4)));val=np.einsum('ki,kij,kj->k',x,qq,x)
  return float(max(0,val[1]if arm=='A'else val[1:].mean()))
 def push(i,j):
  if eligible(i,j):
   for k,l in ((i,j),(j,i)):heapq.heappush(heap,(cost(k,l),k,l,int(ver[k]),int(ver[l])))
 E=np.unique(np.sort(np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]),axis=1),axis=0)
 initial=sum(eligible(int(i),int(j))for i,j in E);assert initial==Q1['actualQualifiedUntexturedEligibleEdgeCount']
 for i,j in E:push(int(i),int(j))
 def check(i,j,shared,affected):
  fs=sorted(affected-shared)
  old=np.asarray([fl[k]for k in fs],int);new=np.where(old==j,i,old);keys=np.sort(new,axis=1)
  if np.any(keys[:,1:]==keys[:,:-1])or len(np.unique(keys,axis=0))!=len(keys):return None
  a=V[:,old];b=V[:,new]
  n1=np.cross(a[:,:,1]-a[:,:,0],a[:,:,2]-a[:,:,0]);n2=np.cross(b[:,:,1]-b[:,:,0],b[:,:,2]-b[:,:,0]);a0=np.linalg.norm(n1,axis=2);b0=np.linalg.norm(n2,axis=2)
  eps=q['minTwiceAreaM2']*1e6
  if np.any(a0<=eps)or np.any(b0<=np.maximum(eps,q['minRelativeFaceArea']*a0))or np.any(np.einsum('kfj,kfj->kf',n1,n2)<q['minFacetDot']*a0*b0):return None
  return list(zip(fs,map(tuple,new.tolist())))
 while heap and nf>target and time.perf_counter()-t0<=180:
  val,i,j,v1,v2=heapq.heappop(heap)
  if not eligible(i,j)or v1!=ver[i]or v2!=ver[j]:cnt['stale_or_guard']+=1;continue
  shared=vf[i]&vf[j];ni=neigh(i);nj=neigh(j);op={x for k in shared for x in fl[k]if x not in (i,j)}
  if len(op)!=2 or ni&nj!=op:cnt['link_reject']+=1;continue
  affected=vf[i]|vf[j];ch=check(i,j,shared,affected)
  if ch is None:cnt['same_rest_and_all_dev_area_orientation_reject']+=1;continue
  touch=ni|nj|{i,j}
  for k in affected:
   for v in fl[k]:vf[v].remove(k)
  for k in shared:fl[k]=None
  for k,row in ch:
   fl[k]=row
   for v in row:vf[v].add(k)
  Q[:,i]+=Q[:,j];alive[j]=False;cluster[i]|=cluster[j];cluster[j]=set();assert not vf[j];nf-=2;touch|=neigh(i)
  for k in touch:ver[k]+=1
  for k in sorted(touch):
   if alive[k]:
    for u in sorted(neigh(k)):push(k,u)
  hist.append((i,j,val))
  if len(hist)%500==0:print(arm,len(hist),'T',nf,'wall',time.perf_counter()-t0,flush=True)
 ids=np.asarray([i for i,k in enumerate(fl)if k is not None]);ff=np.asarray([fl[i]for i in ids]);used=np.unique(ff);T,e,c=topo(P,ff)
 assert len(ff)==nf and np.array_equal(e[c==1],s['bd']) and T['Euler']==-2 and T['components']==1 and T['nonmanifold']==T['sameDirected']==T['duplicateTriangles']==0
 assert np.isin(np.flatnonzero(L),used).all()
 protected=np.flatnonzero(L[F].all(1));ids_to={v:i for i,v in enumerate(ids)};assert all(x in ids_to for x in protected) and np.array_equal(ff[[ids_to[x]for x in protected]],F[protected])
 support=[]
 for row in ff:
  v=set()
  for k in row:
   for j in cluster[k]:v|=orig_faces[j]
  support.append(sorted(v))
 f=D/'private-lineage'/f'{arm}.json';dump(f,{'sourceFaceIDs':ids.tolist(),'sourcePhysicalCorners':ff.tolist(),'sourceVertexCluster':{str(i):sorted(cluster[i])for i in used},'perCandidateFaceOriginalSupport':support,'collapseHistory':hist})
 mapfile=D/'private-lineage'/f'{arm}.npz';mp=np.full(len(P),-1,int);mp[used]=np.arange(len(used));np.savez_compressed(mapfile,source_face_ids=ids,source_F=ff,used=used,native_I=mp[ff],unchanged=np.all(ff==F[ids],axis=1))
 return {'actualTargetReached':len(ff)==target,'actualNativeTopology':T,'actualCollapses':len(hist),'actualInitialLegalEdges':initial,'actualExactProtectedRimHaloVertices':int(L.sum()),'actualAllCornerLockedSourceFacesExact':len(protected),'actualSourceSupportMaxCount':max(map(len,support)),'actualSourceSupportMedianCount':float(np.median(list(map(len,support)))),'actualUnchangedDirectedSourceFaces':int(np.sum(np.all(ff==F[ids],axis=1))),'actualPrivateOriginalLineageSHA256':S(f),'actualPrivateNativeMapSHA256':S(mapfile),'actualIdenticalCommonLegalGuardsRejections':dict(cnt),'actualReductionWallSeconds':time.perf_counter()-t0}
def export(arm):
 # Only after both reductions frozen; copy exact original all native raw attrs and
 # authored morph deltas at survivors, including held channels, no fit or ranking.
 assert S(SRC)==EXPECT;m=PosedGLB(SRC);d=copy.deepcopy(m.doc);old=m.file.bin;bb=bytearray(old)
 n=C['sourceNodeID'];pr=d['meshes'][d['nodes'][n]['mesh']]['primitives'][0];original=copy.deepcopy(pr);z=np.load(D/'private-lineage'/f'{arm}.npz');used=z['used'];FI=z['native_I']
 def add(aid,x,target):
  a=d['accessors'][aid];dt=raw(m,aid).dtype;assert x.dtype==dt
  bb.extend(bytes((-len(bb))%4));o=len(bb);bb.extend(np.ascontiguousarray(x).tobytes())
  v={'buffer':0,'byteOffset':o,'byteLength':x.nbytes,'target':target};i=len(d['bufferViews']);d['bufferViews'].append(v)
  a=copy.deepcopy(a);a.update(bufferView=i,count=len(x));a.pop('byteOffset',None);x0=x.reshape(len(x),-1);a['min']=x0.min(0).tolist();a['max']=x0.max(0).tolist()
  i=len(d['accessors']);d['accessors'].append(a);return i
 for k,a in original['attributes'].items():pr['attributes'][k]=add(a,raw(m,a)[used],34962)
 for j,t in enumerate(original['targets']):
  for k,a in t.items():pr['targets'][j][k]=add(a,raw(m,a)[used],34962)
 a=original['indices'];pr['indices']=add(a,FI.astype(raw(m,a).dtype).reshape(-1,1),34963)
 d['buffers'][0]['byteLength']=len(bb);js=json.dumps(d,separators=(',',':'),ensure_ascii=False).encode();js+=b' '*((-len(js))%4);bb.extend(bytes((-len(bb))%4))
 p=D/'candidates'/f'{arm}.glb';total=28+len(js)+len(bb)
 with p.open('xb')as f:f.write(struct.pack('<4sII',b'glTF',2,total)+struct.pack('<I4s',len(js),b'JSON')+js+struct.pack('<I4s',len(bb),b'BIN\0')+bb)
 g=PosedGLB(p);assert bytes(g.file.bin[:len(old)])==bytes(old)
 p2=g.doc['meshes'][g.doc['nodes'][n]['mesh']]['primitives'][0]
 for k,a in original['attributes'].items():assert np.array_equal(raw(g,p2['attributes'][k]),raw(m,a)[used])
 for j,t in enumerate(original['targets']):
  for k,a in t.items():assert np.array_equal(raw(g,p2['targets'][j][k]),raw(m,a)[used])
 assert np.array_equal(raw(g,p2['indices']).ravel().reshape(-1,3),FI)
 x=copy.deepcopy(g.doc);x['meshes'][x['nodes'][n]['mesh']]['primitives'][0]=original;x['accessors']=x['accessors'][:len(m.doc['accessors'])];x['bufferViews']=x['bufferViews'][:len(m.doc['bufferViews'])];x['buffers']=m.doc['buffers'];assert x==m.doc
 return {'actualCandidateGLBSHA256':S(p),'actualWholeCandidateBytes':p.stat().st_size,'actualOriginalEntireBinPrefixBytes':len(old),'actualOriginalAllOtherNativeDescriptorsExact':True,'actualAllSelectedSurvivingOriginalNativeBaseAndFourPNMorphRowsBitExact':True,'actualCandidateNativeT':len(FI),'actualCandidateNativeRawV':len(used)}
if __name__=='__main__':
 for n in ('prereg.sha256','qualification-lock.sha256','untextured-scope-lock.sha256'):lock(n)
 assert Q1['qualified'] and not L0['qualified'] and S(D/'private-source-geometry.npz')==L0['actualPrivateSourceGeometrySHA256']
 (D/'private-lineage').mkdir(exist_ok=False);s=np.load(D/'private-source-geometry.npz');result={}
 for arm in 'AB':result[arm]=reduce(arm,s);print(arm,result[arm],flush=True)
 dump(D/'reduction-receipt.json',{'scope':'Both endpoint reduction rankings read only frozen source geometry/normal and actual development worlds/weights and train morph P; no original held source geometry in reducer. Matched untextured UV scope, no target forcing, original body/head context unchanged.','roles':result})
 if not all(x['actualTargetReached']for x in result.values()):print('GUARD-LIMITED STOP');raise SystemExit(3)
 # freeze both selection maps before held source original key data read for exact byte export
 paths=[D/'reduction-receipt.json']+sorted((D/'private-lineage').glob('*'));(D/'selection-freeze.sha256').write_text(''.join(f'{S(p)}  {p.relative_to(D)}\n'for p in paths))
 (D/'candidates').mkdir(exist_ok=False)
 receipt={}
 for arm in 'AB':
  t=time.perf_counter();receipt[arm]=export(arm);receipt[arm]['actualExportWallSeconds']=time.perf_counter()-t;print(arm,receipt[arm],flush=True)
 dump(D/'candidate-receipt.json',{'actualProspectiveLockSHA256':S(D/'prereg.sha256'),'actualSelectionFreezeSHA256':S(D/'selection-freeze.sha256'),'roles':receipt})
