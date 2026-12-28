"""Append one genuine native morph stress clip without changing original role geometry."""
import argparse,struct,json,hashlib
from pathlib import Path
import numpy as np
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
assert sha(a.source)=='e43f7d2e9a521cab0f27e3834fe471696aeed376fa0d69545d2392a5c9d72775';raw=a.source.read_bytes();l=struct.unpack_from('<I',raw,12)[0];j=json.loads(raw[20:20+l]);old=raw[28+l:];b=bytearray(old);n0=len(j['accessors']);v0=len(j['bufferViews'])
def add(x):
 x=np.asarray(x,dtype='<f4').ravel();b.extend(b'\x00'*(-len(b)%4));off=len(b);b.extend(x.tobytes());j['bufferViews'].append({'buffer':0,'byteOffset':off,'byteLength':x.nbytes});j['accessors'].append({'bufferView':len(j['bufferViews'])-1,'componentType':5126,'count':len(x),'type':'SCALAR','min':[float(x.min())],'max':[float(x.max())]});return len(j['accessors'])-1
times=add([0,.15,.30,.45,.65,.85,1.])
blink=add([[0,0,0],[1,0,0],[0,1,0],[0,0,1],[0,1,0],[1,0,0],[0,0,0]])
jaw=add([0,.25,.5,1,.5,.25,0]);channels=[];names=[]
for i,n in enumerate(j['nodes']):
 if 'mesh' not in n:continue
 m=j['meshes'][n['mesh']];k=m.get('extras',{}).get('targetNames',[])
 if not k:continue
 if k==['Blink_1_3','Blink_2_3','Blink']:s=0
 elif k==['Lips_part']:s=1
 else:raise ValueError(k)
 channels.append({'sampler':s,'target':{'node':i,'path':'weights'}});names.append(n['name'])
assert len(names)==15
j['animations'].append({'name':'Q9e5_BlinkJaw','samplers':[{'input':times,'output':x,'interpolation':'LINEAR'}for x in [blink,jaw]],'channels':channels})
b.extend(b'\0'*(-len(b)%4));j['buffers'][0]['byteLength']=len(b);q=json.dumps(j,separators=(',',':')).encode();q+=b' '*(-len(q)%4)
a.out.write_bytes(struct.pack('<4sII',b'glTF',2,28+len(q)+len(b))+struct.pack('<II',len(q),0x4e4f534a)+q+struct.pack('<II',len(b),0x004e4942)+b)
assert b[:len(old)]==old
print(json.dumps({'source':sha(a.source),'native_control_sha256':sha(a.out),'actual_old_clips':29,'new_test_clip':'Q9e5_BlinkJaw','target_meshes':names,'bytes':a.out.stat().st_size,'new_accessors':len(j['accessors'])-n0,'new_bufferViews':len(j['bufferViews'])-v0,'original_binary_prefix_exact':True},indent=2))
