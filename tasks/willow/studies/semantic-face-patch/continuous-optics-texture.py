"""Install original procedural iris PNG in standard glTF material without
altering any exported physical/accessor data or node structure."""
from pathlib import Path
import json,struct,sys,hashlib
D=Path(sys.argv[1] if len(sys.argv)>1 else 'dist/face-semantic-study');S=sys.argv[2] if len(sys.argv)>2 else 'continuous-eye-optics';raw=(D/(S+'-untextured.glb')).read_bytes();nj,t=struct.unpack_from('<II',raw,12);assert t==0x4E4F534A;g=json.loads(raw[20:20+nj]);nb,t=struct.unpack_from('<II',raw,20+nj);assert t==0x004E4942;buf=raw[28+nj:28+nj+nb];img=(D/'continuous-eye-optics-iris.png').read_bytes();start=len(buf);assert start%4==0
buf+=img;buf+=b'\0'*((-len(buf))%4)
g['bufferViews'].append({'buffer':0,'byteOffset':start,'byteLength':len(img)})
g['images']=[{'bufferView':len(g['bufferViews'])-1,'mimeType':'image/png','name':'Original procedural iris pigment'}];g['samplers']=[{'magFilter':9729,'minFilter':9729,'wrapS':33071,'wrapT':33071}];g['textures']=[{'sampler':0,'source':0}];g['buffers'][0]['byteLength']=len(buf)
m=[a for a in g['materials']if a['name']=='Original procedural iris pigment'];assert len(m)==1
m[0]['pbrMetallicRoughness']['baseColorTexture']={'index':0}
j=json.dumps(g,separators=(',',':')).encode();j+=b' '*((-len(j))%4)
out=struct.pack('<4sII',b'glTF',2,12+8+len(j)+8+len(buf))+struct.pack('<II',len(j),0x4E4F534A)+j+struct.pack('<II',len(buf),0x004E4942)+buf
(D/(S+'.glb')).write_bytes(out);print('Actual fixed optical GLB',hashlib.sha256(out).hexdigest())
