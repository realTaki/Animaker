"""One bounded native-weight-only correction. True rest spatial weight owner for all hair shared rails.
Motivation prior actual ±18° head motion rotated lower locks into actual torso/coat. Upper roots exactly Head.
Same actual 58,407T, all P/I/N/UV/morph/material, joints and animation unchanged. No hidden geometry fit or retune."""
from pathlib import Path
import sys,struct,json,hashlib,time
import numpy as np
D=Path(__file__).parent;src=D/'stage/pilot-round2.glb';dst=D/'stage/pilot-motion.glb'
sha=lambda b:hashlib.sha256(b).hexdigest();raw=src.read_bytes();assert sha(raw)=='8f27b73a764e054918861c8aa4788a856c64c61da063ae3512f2eb28fdc5f744'
l=struct.unpack_from('<I',raw,12)[0];doc=json.loads(raw[20:20+l]);off=28+l;buf=bytearray(raw[off:]);original=bytes(buf);dt={5123:'<u2',5126:'<f4'}
names={doc['nodes'][j]['name']:i for i,j in enumerate(doc['skins'][0]['joints'])}
def span(i):
 a=doc['accessors'][i];v=doc['bufferViews'][a['bufferView']];size={'VEC3':3,'VEC4':4}[a['type']]
 b=v.get('byteOffset',0)+a.get('byteOffset',0);n=a['count']*size*np.dtype(dt[a['componentType']]).itemsize
 assert n==v['byteLength'] and v.get('byteStride')is None
 return b,n,(a['count'],size),dt[a['componentType']]
def arr(i):
 o,n,shape,dtype=span(i);return np.frombuffer(buf,dtype=dtype,count=shape[0]*shape[1],offset=o).reshape(shape).copy()
def write(i,x):
 o,n,shape,dtype=span(i);data=np.asarray(x,dtype=dtype).tobytes();assert len(data)==n;buf[o:o+n]=data;return(o,n)
def sm(x):
 x=np.clip(x,0,1);return x*x*(3-2*x)
records=[];expected=[];tuples={}
for node in doc['nodes']:
 if 'mesh' not in node or not node['name'].startswith('Hair.'):continue
 m=doc['meshes'][node['mesh']];a=m['primitives'][0]['attributes'];P=arr(a['POSITION']);Jold=arr(a['JOINTS_0']);Wold=arr(a['WEIGHTS_0'])
 # Source-supported clearance at y~1.39–1.27 across collar: broad lower chest anchor, not head-locked hair.
 # t=0 above1.50m, t=1 below1.34m, exact same rule for all coincident rest positions.
 t=sm((1.50-P[:,1].astype(float))/.16);s=sm((P[:,0].astype(float)+.035)/.07)
 W=np.c_[1-t,.88*t,.12*t*s,.12*t*(1-s)].astype(np.float32)
 J=np.tile([names['Head'],names['spine_03'],names['NewHairL_0'],names['NewHairR_0']],(len(P),1)).astype(np.uint16)
 # Zero-weight slot zero and exact root unchanged from prior exporter after normalization.
 J[W==0]=0
 keep=t==0;J[keep]=Jold[keep];W[keep]=Wold[keep]
 for p,j,w in zip(P,J,W):
  k=p.tobytes();v=(j.tobytes(),w.tobytes())
  if k in tuples:assert tuples[k]==v,'coincident root/rail received inconsistent weight'
  tuples[k]=v
 expected.extend([write(a['JOINTS_0'],J),write(a['WEIGHTS_0'],W)])
 changed=np.any(J!=Jold,1)|np.any(W!=Wold,1);records.append({'name':node['name'],'V':len(P),'changedV':int(changed.sum()),'exactUnchangedRoots':int(keep.sum()),'maxChest':float(W[:,1].max()),'maxHairDriven':float(W[:,2:].sum(1).max()),'maxWeightError':float(np.max(abs(W.sum(1)-1)))})
# Preserve exact original JSON bytes, all other BIN ranges, all metadata. Only real hair J/W accessor bytes may differ.
mask=np.zeros(len(buf),bool)
for a,n in expected:mask[a:a+n]=True
old=np.frombuffer(original,np.uint8);new=np.frombuffer(buf,np.uint8);diff=old!=new
assert not np.any(diff&~mask);res=raw[:off]+buf;dst.write_bytes(res)
receipt={'sourceSHA':sha(raw),'candidateSHA':sha(res),'exactJSON':True,'differentBINBytes':int(diff.sum()),'allowedJ/WAccessorSpans':len(expected),'otherBINBytesExact':True,'records':records,'coincidentRestTuples':len(tuples),'field':'same world rest position -> Head above1.50m; smoothstep to chest .88 and driven hair chain .12 by 1.34m; lateral smoothstep at ±35mm; no source geometry changed','scope':'single prospective field; no fit/retune; true native same clips and static geometry'}
(D/'stage/motion-weight-receipt.json').write_text(json.dumps(receipt,indent=2));print(receipt['candidateSHA'],receipt['differentBINBytes'],sum(r['changedV']for r in records),sum(r['exactUnchangedRoots']for r in records),flush=True)
