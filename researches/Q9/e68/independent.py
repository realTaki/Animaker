"""Independent source/candidate raw GLB struct decode and exact native direct full pose data."""
from source import *
import struct,copy
def parse(path):
 b=path.read_bytes();assert struct.unpack_from('<4sII',b)==(b'glTF',2,len(b))
 n,k=struct.unpack_from('<II',b,12);assert k==0x4e4f534a and n%4==0
 d=json.loads(b[20:20+n]);m,k=struct.unpack_from('<II',b,20+n);assert k==0x004e4942 and m%4==0 and 28+n+m==len(b)
 return d,memoryview(b)[28+n:]
def view(d,b,i):
 v=d['bufferViews'][i];o=v.get('byteOffset',0);return b[o:o+v['byteLength']]
def proof(old,new,row):
 a,A=parse(old);b,B=parse(new);v=a['bufferViews'];w=b['bufferViews']
 assert len(a['accessors'])==len(b['accessors'])==row['actualOriginalAccessorCount'] and a['skins']==b['skins'] and len(a['skins'])==row['actualOriginalSkinCount']and a['nodes']==b['nodes']
 # Independently recover complete original matrix accessor and dedicated view set,
 # not relying on compaction plan or original writer's map.
 iv=[a['accessors'][s['inverseBindMatrices']]['bufferView']for s in a['skins']]
 canonical=iv[0];gone=set(iv[1:]);assert len(set(iv))==len(iv)
 kept=[i for i in range(len(v))if i not in gone];mapping={old:i for i,old in enumerate(kept)}
 for k in gone:mapping[k]=mapping[canonical]
 assert row['actualOldViewToNewViewMapSHA256']==digest(np.asarray([mapping[k]for k in range(len(v))],'<i8'))
 assert len(kept)==len(w) and sorted(gone)==row['actualDroppedDuplicateOldViewIDs'] and canonical==row['actualPreservedCanonicalOldViewID']
 x=copy.deepcopy(a);x['bufferViews']=[copy.deepcopy(v[i])for i in kept];total=0
 for oldview in kept:
  i=mapping[oldview];assert view(a,A,oldview)==view(b,B,i);x['bufferViews'][i]['byteOffset']=w[i]['byteOffset'];total+=len(view(a,A,oldview))
 # Verify every original old view's exact full data including duplicate IBM payloads.
 # For deleted original view this means canonical target contains the same exact source bytes.
 assert all(view(a,A,i)==view(b,B,mapping[i])for i in range(len(v)))
 for obj in x['accessors']:obj['bufferView']=mapping[obj['bufferView']]
 for im in x.get('images',[]):im['bufferView']=mapping[im['bufferView']]
 x['buffers'][0]['byteLength']=b['buffers'][0]['byteLength'];assert x==b
 # Candidate ref graph permits only explicit known shared IBM canonical view aliases.
 vr=view_refs(b);oldvr=view_refs(a);assert set(vr)==set(range(len(w)));expected=[('accessor',s['inverseBindMatrices'])for s in a['skins']]
 assert sorted(vr[mapping[canonical]])==sorted(expected)
 for k,l in vr.items():
  if k==mapping[canonical]:continue
  oldview=kept[k];assert sorted(l)==sorted(oldvr[oldview])
 ng=NativeGLB(new.read_bytes());og=NativeGLB(old.read_bytes());_,pad=actual_order(ng)
 # All original accessors decoded independently exact (all original JOINTS/WEIGHTS, sparse targets not supported by this source schema).
 assert all(np.array_equal(og.array(i),ng.array(i))for i in range(len(og.doc['accessors'])))
 for i in row['actualPreservedUnusedAccessorIDs']:assert view(a,A,a['accessors'][i]['bufferView'])==view(b,B,b['accessors'][i]['bufferView'])
 assert len(B)-len(A)==-row['actualLogicalIBMByteSavings']
 return {'actualAllOriginalSkinIDsAndMetadataExact':True,'actualAllOriginalAccessorsNumericAndMetadataExceptAllowedViewRefExact':True,'actualOriginalAllNativeNodeAndSceneIDMetadataExact':True,'actualAllOriginalViewPayloadsExactViaMapping':True,'actualAllOriginalOtherViewPayloadsExact':len(v)-len(iv),'actualOriginalAccessorsPreservedCount':len(og.doc['accessors']),'actualAllOriginalUnusedAccessorsAndPayloadsExact':True,'actualRetainedUniqueViewPayloadBytes':total,'actualOriginalExactDuplicateViewAliasOnlyExpected':True,'actualActualCandidateCanonicalViewReferenceCount':len(expected),'actualOriginalMatrixAccessorRoster':[s['inverseBindMatrices']for s in a['skins']],'actualCandidateZeroPadBytes':pad,'actualIndependentOriginalMatrixBytesSHA256':H(view(a,A,canonical).tobytes())}
def native_pose(A,B,c,out,role):
 pa=A.parts(clip=c['clip'],time=c['time'],morphs=c['morphs']);pb=B.parts(clip=c['clip'],time=c['time'],morphs=c['morphs']);assert [p.name for p in pa]==[p.name for p in pb]
 n=t=0;D1=[]
 p=hashlib.sha256();f=hashlib.sha256()
 for x,y in zip(pa,pb):
  assert x.two_sided==y.two_sided and np.array_equal(x.triangles,y.triangles)and np.array_equal(x.points,y.points)
  p.update(x.points.astype('<f8').tobytes());f.update(x.triangles.astype('<i8').tobytes());n+=len(x.points);t+=len(x.triangles);D1.append(x.points)
 f0=out/(role+'-'+c['id']+'.npy');np.save(f0,np.vstack(D1).astype('<f8'))
 return {'actualCase':c,'actualFullDirectNativeWorldFloat64SHA256BothExact':p.hexdigest(),'actualFullDirectNativeTriangleIndexSHA256BothExact':f.hexdigest(),'actualAllNativeOriginalWorldAndTrianglesNumericExact':True,'actualStrictGeometryPredicateInputIdentical':True,'actualRawNativeVertices':n,'actualNativeTriangles':t,'actualDirectNativeWorldPrivateSHA256':S(f0)}
if __name__=='__main__':
 check_lock('candidate-freeze.sha256');r=J(D/'candidate-receipt.json');O=D/'private-direct';O.mkdir(exist_ok=False);out={}
 for role,v in SOURCE.items():
  t=time.perf_counter();old=v['path'];new=D/'candidates'/f'{role}.glb';row=r['roles'][role];assert S(old)==v['sha']==row['actualSourceSHA256'] and S(new)==row['actualCandidateSHA256']
  p=proof(old,new,row);A=PosedGLB(old);B=PosedGLB(new);p['actualPoses']=[native_pose(A,B,c,O,role)for c in cfg()['cases']if c['role']==role];p['actualWallSeconds']=time.perf_counter()-t;out[role]=p;print(role,len(p['actualPoses']),p['actualIndependentOriginalMatrixBytesSHA256'],p['actualWallSeconds'],flush=True)
 dump(D/'independent-native.json',{'scope':'Independent raw GLB structs, every original accessor+skin+metadata ID (except view references and physical repack) exact, all raw payloads exact via alias only IBM; native true full direct poses P/I exact including unskinned. Exact geometry strict predicate inputs identical at tested states; no redundant crossing replay or source clean claim.','actualCandidateFreezeSHA256':S(D/'candidate-freeze.sha256'),'roles':out})
