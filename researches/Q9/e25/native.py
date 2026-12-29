"""Read and append native diagnostics, one physical source-owned W edit only."""
from pathlib import Path
import json,hashlib,struct,sys,copy
import numpy as np
from scipy.spatial.transform import Rotation
D=Path(__file__).parent;O=Path('${ANIMAKE_SIROINO_SOURCE_AUDIT_ROOT}');R=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(R/'base/qa'));from posed_glb import PosedGLB
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def split(f):
 g=PosedGLB(f);return g,copy.deepcopy(g.doc),bytearray(g.file.bin)
def write(p,doc,buf):
 doc['buffers'][0]['byteLength']=len(buf);j=json.dumps(doc,separators=(',',':'),allow_nan=False).encode();j+=b' '*((-len(j))%4);buf+=b'\0'*((-len(buf))%4)
 p.write_bytes(struct.pack('<4sII',b'glTF',2,28+len(j)+len(buf))+struct.pack('<I4s',len(j),b'JSON')+j+struct.pack('<I4s',len(buf),b'BIN\0')+buf)
def append(source,out,labels):
 g,doc,buf=split(source);nodes={q['name']:i for i,q in enumerate(doc['nodes'])}
 def add(z,typ):
  z=np.ascontiguousarray(z,dtype='<f4');buf.extend(b'\0'*((-len(buf))%4));o=len(buf);b=z.tobytes();buf.extend(b);v=len(doc['bufferViews']);doc['bufferViews'].append({'buffer':0,'byteOffset':o,'byteLength':len(b)});a=len(doc['accessors']);doc['accessors'].append({'componentType':5126,'count':len(z),'type':typ,'bufferView':v});return a
 ti=add(np.array([0.,1.,2.]),'SCALAR');doc['accessors'][ti].update(min=[0.],max=[2.])
 for nm,joints in labels.items():
  samp=[];channels=[]
  for bn,seq in joints.items():
   j=nodes[bn];q=np.array(doc['nodes'][j]['rotation']);r=Rotation.from_quat(q)
   for axis,a in seq:r=r*Rotation.from_euler(axis,a,degrees=True)
   i=add(np.array([q,r.as_quat(),q]),'VEC4');h=len(samp);samp.append({'input':ti,'output':i,'interpolation':'LINEAR'});channels.append({'sampler':h,'target':{'node':j,'path':'rotation'}})
  doc['animations'].append({'name':'HipCal_'+nm,'samplers':samp,'channels':channels})
 write(out,doc,buf)
 a=PosedGLB(out);assert g.file.bin==a.file.bin[:len(g.file.bin)]
 assert all(np.array_equal(g.array(k),a.array(k))for k in range(len(g.doc['accessors'])))
 assert a.doc['animations'][:len(g.doc['animations'])]==g.doc['animations'];return {'sourceSHA':sha(source),'copySHA':sha(out),'allOriginalAccessorArraysExact':len(g.doc['accessors']),'allOriginalClipDefinitionsExact':len(g.doc['animations']),'addedActualDiagnosticClips':list(labels)}
def load(p):
 g=PosedGLB(p);pr=g.doc['meshes'][0]['primitives'][0];at=pr['attributes'];v=g.array(at['_SOURCE_VERTEX_ID']).ravel().astype(int);ids,first,rev=np.unique(v,return_index=True,return_inverse=True);F=rev[g.array(pr['indices']).reshape(-1,3)];J=g.array(at['JOINTS_0']).astype(int);w=g.array(at['WEIGHTS_0']);W=np.zeros((len(v),60))
 for k in range(4):np.add.at(W,(np.arange(len(v)),J[:,k]),w[:,k])
 W/=W.sum(1,keepdims=True);assert np.array_equal(v,ids[rev]) and np.max(abs(W-W[first][rev]))<1e-9
 rawP=g.array(at['POSITION']);assert np.max(abs(rawP-rawP[first][rev]))==0
 return {'g':g,'ids':ids,'row':first,'rev':rev,'rawID':v,'rawP':rawP[first],'F':F,'W':W[first],'Jraw':J,'Wraw':w,'pr':pr,'at':at}
def pose(z,clip=None,morph=None):
 g=z['g'];s=g.parts(clip='HipCal_'+clip if clip else None,time=1.0,morphs=morph or {})[0];p=s.points
 assert np.isfinite(p).all() and np.max(abs(p-p[z['row']][z['rev']]))<1e-9
 return p[z['row']]
def matrices(z,clip=None):
 g=z['g'];w=g.world(moved=g._at_time('HipCal_'+clip,1.)if clip else {});sk=g.doc['skins'][0]
 return np.array([w[j]for j in sk['joints']])@g.array(sk['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1)
def weight_copy(a,out,delta,ids):
 z=load(a);g,doc,buf=split(a);w=z['Wraw'].copy().astype('<f4');j=z['Jraw'];ds=np.zeros(max(z['ids'])+1);ds[ids]=delta;use=np.isin(z['rawID'],ids)
 for i in np.flatnonzero(use):
  a0=np.flatnonzero(j[i]==0);a1=np.flatnonzero(j[i]==1);a0=a0[w[i,a0]>0];a1=a1[w[i,a1]>0];assert len(a0)==1 and len(a1)==1
  d=ds[z['rawID'][i]]*w[i].sum(dtype=float);w[i,a0[0]]=np.float32(float(w[i,a0[0]])-d);w[i,a1[0]]=np.float32(float(w[i,a1[0]])+d)
  assert min(w[i])>=0
 ac=z['at']['WEIGHTS_0'];v=doc['bufferViews'][doc['accessors'][ac]['bufferView']];assert 'byteStride'not in v and doc['accessors'][ac].get('byteOffset',0)==0
 assert v['byteLength']==w.nbytes;off=v['byteOffset'];buf[off:off+w.nbytes]=w.tobytes();write(out,doc,buf)
 b=load(out);gb=b['g'];same=[k for k in range(len(g.doc['accessors']))if np.array_equal(g.array(k),gb.array(k))];assert set(range(len(g.doc['accessors'])))-set(same)=={ac}
 assert g.doc==gb.doc and np.array_equal(z['Jraw'],b['Jraw'])
 assert g.file.bin[:off]==gb.file.bin[:off]and g.file.bin[off+w.nbytes:]==gb.file.bin[off+w.nbytes:]
 assert np.array_equal(z['Wraw'][~use],b['Wraw'][~use]);return {'actualASHA':sha(a),'actualBSHA':sha(out),'actualOnlyWeightAccessorChanged':ac,'allOtherActualAccessorArraysExact':len(same),'actualDocsExactlyEqual':True,'actualAllNonWeightBytesExact':True,'actualRawEditedInfluenceRows':int(np.sum(use)),'actualChangedPhysicalWeightRows':int(np.sum(np.any(z['W']!=b['W'],axis=1))),'actualMaxWeightNormalizedError':float(np.max(abs(b['W'].sum(1)-1)))}
if __name__=='__main__':
 q=json.load(open(D/'clips.json'));ro={**q['train'],**q['held']};out={'source':append(O/'PC-original-copy.glb',D/'source-native.glb',ro),'A':append(O/'Mobile-original-copy.glb',D/'A-native.glb',ro)};print(out);(D/'native-clips-receipt.json').write_text(json.dumps(out,indent=2)+'\n')
