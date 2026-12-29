"""Independent raw GLB byte/descriptor/numeric and direct native actual posed P/I parity."""
from source_qualified import *
from copy import deepcopy
import struct
def parse(path):
 b=path.read_bytes();assert struct.unpack_from('<4sII',b)==(b'glTF',2,len(b))
 n,k=struct.unpack_from('<II',b,12);assert k==0x4e4f534a
 d=json.loads(b[20:20+n]);m,k=struct.unpack_from('<II',b,20+n);assert k==0x004e4942 and 28+n+m==len(b)
 return b,d,memoryview(b)[28+n:]
def view(d,b,i):v=d['bufferViews'][i];o=v.get('byteOffset',0);return b[o:o+v['byteLength']]
def proof(old,new,rec):
 _,a,A=parse(old);_,b,B=parse(new);c=deepcopy(b);sel={v['bufferViewID']:v for v in rec['actualSelectedStreams']}
 assert len(a['bufferViews'])==len(b['bufferViews']) and len(a['accessors'])==len(b['accessors'])
 uv=0;ub=0;idx=0;rows=[]
 for i,(v,w) in enumerate(zip(a['bufferViews'],b['bufferViews'])):
    x=deepcopy(w)
    if 'byteOffset'in v:x['byteOffset']=v['byteOffset']
    else:x.pop('byteOffset',None)
    if i in sel:
       r=sel[i];j=r['accessorID'];ui=np.frombuffer(view(a,A,i),'<u4');vi=np.frombuffer(view(b,B,i),'<u2');assert np.array_equal(ui,vi.astype('<u4'))and ui.size==vi.size==r['actualCount']and int(vi.max())<=65534
       assert a['accessors'][j]['componentType']==5125 and b['accessors'][j]['componentType']==5123 and sha(ui.tobytes())==r['actualSourceNumericIndexU32SHA256'];c['accessors'][j]['componentType']=5125;x['byteLength']=v['byteLength'];idx+=len(ui)
       rows.append({'actualOriginalAccessorID':j,'actualOriginalBufferViewID':i,'actualNumericSequenceU32SHA256':sha(ui.tobytes()),'actualCandidateNumericSequenceU32SHA256':sha(vi.astype('<u4').tobytes()),'actualCount':len(ui),'actualMaximum':int(vi.max()),'actualExactOrderAndPhysicalFaceIDs':True})
    else:
       oldraw=view(a,A,i);newraw=view(b,B,i);assert oldraw==newraw;uv+=1;ub+=len(oldraw)
    c['bufferViews'][i]=x
 c['buffers'][0]['byteLength']=a['buffers'][0]['byteLength'];assert c==a
 for i in rec['actualPreservedUnreferencedAccessorIDs']:
    x=a['accessors'][i];y=b['accessors'][i];assert x==y and view(a,A,x['bufferView'])==view(b,B,y['bufferView'])
 return {'actualAllOtherBufferViewPayloadCountExact':uv,'actualAllOtherViewPayloadBytesExact':ub,'actualSelectedOriginalIndicesExactNumericOrderCount':idx,'actualAllOriginalDescriptorMetadataExceptAllowedLayoutAndTypeExact':True,'actualAllOriginalUnusedAccessorsAndPayloadsExact':True,'actualAllOriginalIndexTriangleFaceIDsSame':True,'actualActualSelectedRows':rows}
def poses(A,B,case):
 pa=A.parts(clip=case['clip'],time=case['time'],morphs=case['morphs']);pb=B.parts(clip=case['clip'],time=case['time'],morphs=case['morphs']);assert [p.name for p in pa]==[p.name for p in pb]
 p=hashlib.sha256();f=hashlib.sha256();n=0;t=0
 for x,y in zip(pa,pb):
    assert x.two_sided==y.two_sided and np.array_equal(x.triangles,y.triangles)and np.array_equal(x.points,y.points)
    p.update(x.points.astype('<f8').tobytes());f.update(x.triangles.astype('<i8').tobytes());n+=len(x.points);t+=len(x.triangles)
 return {'actualCase':case,'actualNativePoseWorldFloat64SHA256BothExact':p.hexdigest(),'actualOriginalPhysicalFaceOrderSHA256BothExact':f.hexdigest(),'actualAllOriginalWorldCoordinatesAndTrianglesNumericExact':True,'actualNativeRawV':n,'actualNativeT':t,'actualStrictPhysicalPairPredicateInputExactlySame':True}
if __name__=='__main__':
 for l in (D/'candidate-freeze.sha256').read_text().splitlines():
  h,p=l.split(maxsplit=1);assert S(D/p)==h
 r=json.load(open(D/'candidate-receipt.json'));cf=json.load(open(D/'config.json'));out={}
 for role,v in SOURCE.items():
  t=time.monotonic();old=v['path'];new=D/'candidates'/f'{role}.glb';assert S(old)==v['sha']==r['roles'][role]['actualSourceSHA256']and S(new)==r['roles'][role]['actualCandidateSHA256']
  proofrow=proof(old,new,r['roles'][role]);A=PosedGLB(old);B=PosedGLB(new);proofrow['actualPoses']=[poses(A,B,c)for c in cf['cases']if c['role']==role];proofrow['actualWallSeconds']=time.monotonic()-t
  out[role]=proofrow;print(role,proofrow['actualSelectedOriginalIndicesExactNumericOrderCount'],len(proofrow['actualPoses']),proofrow['actualWallSeconds'],flush=True)
 (D/'independent-native.json').write_text(json.dumps({'scope':'Independent raw struct GLB parse and native posed direct reader. Every original nonselected complete buffer-view byte exact including unused accessors, source indices numerically identical ordered triples, original all standard source metadata exactly except index componentType and binary layout. Since exact full posed P/I inputs and source face IDs, any deterministic geometry-only strict pair predicate has identical inputs; no redundant expensive crossing replay and no claim original source is clean.','actualCandidateFreezeSHA256':S(D/'candidate-freeze.sha256'),'roles':out},indent=2)+'\n')
