"""Actual native full role GLB append-only replacement of one existing connected left glove component."""
import json,hashlib,struct,sys
from pathlib import Path
import numpy as np
from prepare import import_module,sha
R=Path(__file__).resolve().parent
def read_unchecked(p):
 z=p.read_bytes();l=struct.unpack_from('<I',z,12)[0];return json.loads(z[20:20+l]),z[28+l:]
def write(j,b,p):
 j['buffers'][0]['byteLength']=len(b);z=json.dumps(j,separators=(',',':'),allow_nan=False).encode();z+=b' '*((-len(z))%4);p.write_bytes(struct.pack('<4sII',b'glTF',2,12+8+len(z)+8+len(b))+struct.pack('<II',len(z),0x4e4f534a)+z+struct.pack('<II',len(b),0x004e4942)+b)
def main():
 src=Path(sys.argv[1]);S=import_module('native_helper',Path(sys.argv[2]));J,bb=S.read(src);A,F,p=S.geom(J,bb,190);D=np.load(R/'source'/'hand-private.npz');raw=D['rawIDs'];fi=D['faceIDs'];vr=np.ones(len(A['POSITION']),bool);vr[raw]=0;fr=np.ones(len(F),bool);fr[fi]=0;assert np.all(vr[F[fr]])
 idx=np.flatnonzero(vr);mp=np.full(len(vr),-1,int);mp[idx]=np.arange(len(idx));oldF=mp[F[fr]];rows={}
 for arm in 'AB':
  j,b=S.read(src);pr=j['meshes'][j['nodes'][190]['mesh']]['primitives'][0];dat=np.load(R/'candidate'/f'{arm}-transfer-private.npz');G=np.load(R/'candidate'/f'{arm}-physical-private.npz');rf=dat['renderI'];rmap=dat['renderToPhysical'];assert np.array_equal(rmap[rf],G['I']);buf=bytearray(b)
  def append(x,target):
   x=np.ascontiguousarray(x);buf.extend(b'\0'*((-len(buf))%4));off=len(buf);buf.extend(x.tobytes());j['bufferViews'].append(dict(buffer=0,byteOffset=off,byteLength=x.nbytes,target=target))
   t={1:'SCALAR',2:'VEC2',3:'VEC3',4:'VEC4'}[x.shape[1]];ct={np.dtype('float32'):5126,np.dtype('uint16'):5123,np.dtype('uint32'):5125}[x.dtype];r=dict(bufferView=len(j['bufferViews'])-1,componentType=ct,count=len(x),type=t)
   if target==34963 or t=='VEC3':r.update(min=x.min(0).tolist(),max=x.max(0).tolist())
   j['accessors'].append(r);return len(j['accessors'])-1
  for k,v in A.items():pr['attributes'][k]=append(np.concatenate([v[idx],dat[k]],axis=0),34962)
  index=np.r_[oldF,rf+len(idx)];assert index.max()<65536;pr['indices']=append(index.astype(np.uint16).reshape(-1,1),34963)
  while len(buf)%4:buf.extend(b'\0')
  out=R/'candidate'/f'{arm}-native.glb';write(j,buf,out);q,b2=read_unchecked(out);x,I,pr2=S.geom(q,b2,190)
  assert b2[:len(bb)]==bb and q['accessors'][:len(J['accessors'])]==J['accessors'] and q['bufferViews'][:len(J['bufferViews'])]==J['bufferViews']
  assert all(np.array_equal(v[:len(idx)],A[k][idx]) and np.array_equal(v[len(idx):],dat[k]) for k,v in x.items());assert np.array_equal(I,index)
  assert q['nodes']==J['nodes'] and q['skins']==J['skins'] and q['animations']==J['animations'] and q['materials']==J['materials'] and q['textures']==J['textures'] and q['images']==J['images']
  assert all(a==b for k,(a,b) in enumerate(zip(q['meshes'],J['meshes'])) if k!=J['nodes'][190]['mesh'])
  rows[arm]=dict(actualGLBSHA256=sha(out),actualBytes=out.stat().st_size,exactOriginalBinaryPrefix=True,exactNativeOldAccessors=True,exactOtherSourceScene=True,exactOriginalRigAndAnimations=True,actualUnrelatedTorsoV=len(idx),actualUnrelatedTorsoT=len(oldF),allUnrelatedTorsoAttributesAndDirectedFacesExact=True,actualNewHandRenderV=len(rmap),actualHandPhysicalV=len(G['P']),actualNewHandT=len(rf),actualFullTorsoV=len(x['POSITION']),actualFullTorsoT=len(I))
 (R/'candidate'/'native-receipt.json').write_text(json.dumps(rows,indent=2));print(rows,flush=True)
if __name__=='__main__':main()
