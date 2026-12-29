"""Actual native engineering parity, not a new held fit or native hair dynamics."""
import sys,json,hashlib,time,copy,struct,collections,subprocess
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[2]
repo,study,Bf,Pf,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(repo/'base/qa'))
from posed_glb import PosedGLB
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(study/'candidate.glb')=='4d9e3e4520b97d89aec863fcbe09191021ffaefda53c5c8b415e09ea5fcb9e2e'
assert sha(Bf)=='5bd09bbdd1d6e5cc5be8ca4830c4b463ab2919d5b0ae74836f8359b6babd5476'
assert sha(Pf)=='debe36af559354a29572f48dccbe0bfddf70018e7152dc8594b22494dd884ede'
assert sha(study/'result.json')=='389a83d9aff4a5028059f4b0d7354f125d550cf093b65741cf3c5ad172c6e9f3'
assert sha(study/'prereg.sha256')=='c44d558d26125b3d44d63c91cf39891a9feb93d8ee0b31625df99fcb227acfd7'
T=time.monotonic();A=PosedGLB(study/'candidate.glb');B=PosedGLB(Bf);P=PosedGLB(Pf)
build=json.load(open(study/'build.json'));poses=json.load(open(study/'poses.json'))['poses']
def get(m,n):
 a=next(q for q in m.surfaces()if q[2]==n)
 return a,{k:m.array(v)for k,v in a[3]['attributes'].items()}
inp={'manju':[]};domains=[]
for x in build['rows']:
 s,c=x['sleeve'],x['cuff'];a,at=get(A,s);b,bt=get(B,s);o,ot=get(B,c)
 # Verify the actual native node skin/common rest coordinate frame, not merely
 # matching coordinate strings. Same skin index refers to same inverse binds/joint order.
 si=A.doc['nodes'][a[0]]['skin'];sj=B.doc['nodes'][o[0]]['skin'];sk=B.doc['nodes'][b[0]]['skin']
 assert si==sj==sk and A.doc['skins'][si]==B.doc['skins'][sj]
 assert np.array_equal(A.array(A.doc['skins'][si]['inverseBindMatrices']),B.array(B.doc['skins'][sj]['inverseBindMatrices']))
 # Current native nodes use exact same world matrices in bind/rest. world() returns
 # dict/array indexed by node; all owner/rest coordinates already in that author frame.
 aw=A.world();bw=B.world();assert np.array_equal(aw[a[0]],bw[o[0]])and np.array_equal(bw[b[0]],bw[o[0]])
 ia=np.array(x['sleeveRows']);ib=np.array(x['cuffRows'])
 assert np.array_equal(at['POSITION'][ia],ot['POSITION'][ib])
 assert np.array_equal(bt['JOINTS_0'][ia],ot['JOINTS_0'][ib])and np.array_equal(bt['WEIGHTS_0'][ia],ot['WEIGHTS_0'][ib])
 assert all(np.array_equal(at[k],bt[k])for k in at if k!='WEIGHTS_0')
 group='Manju owner cuff '+x['side'];d='actual Manju common native skin '+str(si)+' verified rest bind'
 own=[{'group':group,'id':int(i),'point':ot['POSITION'][i].tolist(),'joints':ot['JOINTS_0'][i].tolist(),'weights':ot['WEIGHTS_0'][i].tolist()}for i in ib]
 inp['manju'].append({'side':x['side'],'domain':d,'owner':own,'positions':at['POSITION'].ravel().tolist(),'joints':at['JOINTS_0'].ravel().tolist(),'weights':at['WEIGHTS_0'].ravel().tolist(),'pairs':[{'targetRow':int(i),'group':group,'ownerId':int(j)}for i,j in zip(ia,ib)]})
 domains.append({'side':x['side'],'sameNativeSkinIndex':si,'actualBindMatricesExact':True,'actualWorldRestFrameExact':True,'sourceGroupQualified':True})
# Real Pilot native Hair duplicate positional rows only, not unrelated source
# geometry. Grouping a single existing primitive is an audit, not a rule to
# assign weights across every hair piece.
p,pt=get(P,'Hair/0');Q=pt['POSITION'];J=pt['JOINTS_0'];W=pt['WEIGHTS_0'];_,inv,cnt=np.unique(Q,axis=0,return_inverse=True,return_counts=True)
ii=np.flatnonzero(cnt[inv]>1);physical_groups=int((cnt>1).sum());assert len(ii)==3802 and physical_groups==1865
dom='actual Pilot native Hair/0 same skin and same primitive rest'
inp['pilot']={'domain':dom,'rows':[{'group':'Hair/0 audit','id':int(i),'point':Q[i].tolist(),'joints':J[i].tolist(),'weights':W[i].tolist()}for i in ii]}
inputf=out/'private-input.json';outputf=out/'private-output.json';inputf.write_text(json.dumps(inp,allow_nan=False))
# The JS helper does not see any true output B sleeve weight table, only exact
# source cuff owners and target prior A. Pilot query sees same native raw group.
subprocess.run(['node',str(R/'tools/qa/rest-weight-owner-native-run.mjs'),str(inputf),str(outputf)],check=True)
r=json.load(open(outputf));assert r['pilot']['exactNativeSlotQueries']==3802 and r['pilot']['exactCoordinateGroups']==1865
doc=copy.deepcopy(A.doc);buf=bytearray(A.file.bin);records=[]
for z in r['manju']:
 x=next(x for x in build['rows']if x['side']==z['side']);ar,aa=get(A,x['sleeve']);br,bb=get(B,x['sleeve'])
 joints=np.asarray(z['joints'],'<u2').reshape(-1,4);weights=np.asarray(z['weights'],'<f4').reshape(-1,4)
 assert np.array_equal(joints,bb['JOINTS_0'])and np.array_equal(weights,bb['WEIGHTS_0'])
 assert np.array_equal(weights[:140],aa['WEIGHTS_0'][:140])and np.array_equal(joints,aa['JOINTS_0'])
 assert z['allCoordinateOnlyExact']and z['allNamedExact']and z['qualified']==18 and z['changedRows']==18
 # Actual repaired native A variant re-export from weight-only helper result.
 # Joint bytes are already exact A/B; only append new weight accessor.
 k=ar[3]['attributes']['WEIGHTS_0'];acc=copy.deepcopy(doc['accessors'][k]);acc.pop('byteOffset',None);off=len(buf);buf.extend(weights.tobytes());vi=len(doc['bufferViews']);doc['bufferViews'].append({'buffer':0,'byteOffset':off,'byteLength':weights.nbytes,'target':34962});acc['bufferView']=vi
 ai=len(doc['accessors']);doc['accessors'].append(acc)
 doc['meshes'][doc['nodes'][ar[0]]['mesh']]['primitives'][ar[1]]['attributes']['WEIGHTS_0']=ai
 records.append({k:v for k,v in z.items()if k not in ('joints','weights')}|{'exactFullPriorBJointWeightArrays':True,'unrelatedUpstreamRowsExact':True})
doc['buffers'][0]['byteLength']=len(buf);j=json.dumps(doc,separators=(',',':')).encode();j+=b' '*(-len(j)%4)
data=struct.pack('<4sIII4s',b'glTF',2,28+len(j)+len(buf),len(j),b'JSON')+j+struct.pack('<I4s',len(buf),b'BIN\0')+buf
file=out/'private-repaired.glb';file.write_bytes(data);M=PosedGLB(file)
assert M.file.bin[:len(A.file.bin)]==A.file.bin
for k in ('nodes','skins','animations','scenes','materials','images','textures','samplers'):
 assert M.doc.get(k)==B.doc.get(k)
prepare={x[2]:x[3]for x in M.surfaces()};expect={x[2]:x[3]for x in B.surfaces()};assert set(prepare)==set(expect)
for n,p in prepare.items():
 q=expect[n];assert set(p['attributes'])==set(q['attributes'])
 assert all(np.array_equal(M.array(v),B.array(q['attributes'][k]))for k,v in p['attributes'].items())
 assert np.array_equal(M.triangles(n,p),B.triangles(n,q))
# Prior already scored native rest + 8 fractions, now exact replay only.
posed=[]
for clip,t in poses:
 pp={x.name:x for x in(M.parts(clip=clip,time=t)if clip else M.parts())}
 bb={x.name:x for x in(B.parts(clip=clip,time=t)if clip else B.parts())}
 assert set(pp)==set(bb) and sum(len(x.triangles)for x in pp.values())==51630
 assert all(np.array_equal(pp[n].points,bb[n].points)and np.array_equal(pp[n].triangles,bb[n].triangles)for n in pp)
 posed.append({'clip':clip,'time':t,'exactAllPhysicalPartPositionsAndTriangles':True,'actualParts':len(pp),'activeTriangles':51630})
result={'scope':'Existing actual Manju cuff weight-only A repaired by named owner table; actual previously evaluated B replay only, no new held pose, mesh fit or hair dynamic claim. Separate exact Pilot native Hair duplicate group audit. No raw source arrays exported in receipt.',
 'nativeInputManjuA':sha(study/'candidate.glb'),'priorNativeB':sha(Bf),'nativeInputPilot':sha(Pf),'priorWeightStudyResultSHA':sha(study/'result.json'),'implementationSHA':sha(R/'base/model/rest-weight-owner.mjs'),'constructedNativeReplaySHA':sha(file),'fullNativeAttributeAndIndexReadbackExactPriorB':True,'allNativeRigAndClipsExact':True,'domains':domains,'manjuRows':records,'priorNativePoseReplay':posed,'pilot':r['pilot'],'elapsedSeconds':time.monotonic()-T}
(out/'result-source-safe.json').write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n');print(json.dumps(result,indent=2),flush=True)
