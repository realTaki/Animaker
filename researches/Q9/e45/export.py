"""Native append-only candidate morph from coefficients and permitted actual source raw basis; no target raw geometry read."""
from source import *
import copy,struct
def write(path,d,b):
 d['buffers'][0]['byteLength']=len(b);j=json.dumps(d,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode();j+=b' '*((-len(j))%4);b+=b'\0'*((-len(b))%4)
 path.write_bytes(struct.pack('<4sII',b'glTF',2,12+8+len(j)+8+len(b))+struct.pack('<II',len(j),0x4e4f534a)+j+struct.pack('<II',len(b),0x004e4942)+b)
def append(p,z,c,co,path,tag):
 d=copy.deepcopy(p.doc);n=d['meshes'][0]['extras']['targetNames'];pr=d['meshes'][0]['primitives'][0];b=bytearray(p.file.bin[:d['buffers'][0]['byteLength']]);base=len(b);a={}
 for attr in ('POSITION','NORMAL'):
   arr=np.stack([p.array(z['primitive']['targets'][z['names'].index(k)][attr])for k in c['basis']]);v=np.einsum('i,ijk->jk',co,arr);v[~z['footMask'][z['inv']]]=0.;v=np.ascontiguousarray(v,dtype='<f4');assert np.isfinite(v).all()
   b.extend(b'\0'*((-len(b))%4));off=len(b);b.extend(v.tobytes());vi=len(d['bufferViews']);d['bufferViews'].append({'buffer':0,'byteOffset':off,'byteLength':v.nbytes,'target':34962})
   ai=len(d['accessors']);d['accessors'].append({'bufferView':vi,'componentType':5126,'count':len(v),'type':'VEC3','min':v.min(0).tolist(),'max':v.max(0).tolist()});a[attr]=ai
 pr['targets'].append(a);n.append(tag);d['meshes'][0]['weights'].append(0.0)
 write(path,d,bytes(b));return {'actualNativeAddedTargetName':tag,'actualCandidateSHA256':S(path),'actualNativeOriginalBinaryPrefixByteCount':base,'actualNewNativeAccessorIDs':a,'actualNewNativeFileBytes':path.stat().st_size}
if __name__=='__main__':
 for line in (D/'fit-freeze.sha256').read_text().splitlines():
    h,f=line.split(maxsplit=1);assert S(D/f)==h
 c=cfg();p,z=source();r=json.load(open(D/'fit-result.json'));q=json.load(open(D/'qualification.json'));assert r['actualAllowedBasisSHA256']==q['actualSanitizedKnownBasisSHA256'];O=D/'candidates';O.mkdir(exist_ok=False);out={}
 for a,v in r['arms'].items():
    co=np.asarray(v['best']['coefficients'],float);name='Q9e45_ApproxHighheels_'+a;f=O/f'{a}.glb'
    out[a]=append(p,z,c,co,f,name);print(a,out[a],flush=True)
 (D/'candidate-receipt.json').write_text(json.dumps({'scope':'Native append-only two allowed-basis morph buffers+metadata, no target Highheels raw array read. Original 98 native targets preserved, appended candidate target zero default, source baseline never overwritten.','actualOriginalSourceSHA256':EXPECTED['native'],'actualFitFreezeSHA256':S(D/'fit-freeze.sha256'),'arms':out},indent=2)+'\n')
