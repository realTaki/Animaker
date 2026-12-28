"""Append only two actual physical ear RGB vertex colors / ear unlit material.
Exact previous Q10 skin/UV/PNG and all actual positions/normals/indices/optics.
"""
import os
from pathlib import Path
import struct,json,copy,hashlib,numpy as np
D=Path(os.environ.get('ANIMAKE_WILLOW_STUDY_DIR',str(Path(__file__).resolve().parents[4]/'dist/face-semantic-study')));old=D/'continuous-portable-shade.glb';raw=old.read_bytes();r=json.loads((D/'continuous-ear-appearance-receipt.json').read_text());assert hashlib.sha256(raw).hexdigest()==r['inputGlbSha256']
def parse(raw):
 l,t=struct.unpack_from('<II',raw,12);assert t==0x4E4F534A;j=json.loads(raw[20:20+l]);o=20+l;n,t=struct.unpack_from('<II',raw,o);assert t==0x004E4942;return j,raw[o+8:o+8+n]
g0,b0=parse(raw);g=copy.deepcopy(g0);b=b0;colors=np.load(D/'continuous-ear-appearance-colors.npz')
for i,name in [(7,'right'),(8,'left')]:
 q=g['meshes'][i]['primitives'][0];assert 'COLOR_0'not in q['attributes'];assert q['material']==4;C=np.asarray(colors[name],dtype='<f4');assert C.shape==(g['accessors'][q['attributes']['POSITION']]['count'],3);assert np.isfinite(C).all()and C.min()>=0 and C.max()<=1
 start=len(b);assert start%4==0;b+=C.tobytes();g['bufferViews'].append({'buffer':0,'byteOffset':start,'byteLength':C.nbytes,'target':34962});g['accessors'].append({'bufferView':len(g['bufferViews'])-1,'componentType':5126,'count':len(C),'type':'VEC3','min':C.min(0).tolist(),'max':C.max(0).tolist()});q['attributes']['COLOR_0']=len(g['accessors'])-1
assert all(m['primitives'][0]['material']!=4 for k,m in enumerate(g['meshes'])if k not in (7,8))
g['materials'][4]={'name':'Fixed neutral ear surface pigment, physical geometry unchanged','pbrMetallicRoughness':{'baseColorFactor':[1,1,1,1],'metallicFactor':0,'roughnessFactor':1},'alphaMode':'OPAQUE','extensions':{'KHR_materials_unlit':{}}}
g['buffers'][0]['byteLength']=len(b);j=json.dumps(g,separators=(',',':')).encode();j+=b' '*((-len(j))%4)
out=struct.pack('<4sII',b'glTF',2,12+8+len(j)+8+len(b))+struct.pack('<II',len(j),0x4E4F534A)+j+struct.pack('<II',len(b),0x004E4942)+b
p=D/'continuous-ear-portable.glb';p.write_bytes(out);z,bb=parse(out)
assert bb[:len(b0)]==b0 and z['accessors'][:len(g0['accessors'])]==g0['accessors']and all(z['meshes'][i]==m for i,m in enumerate(g0['meshes'])if i not in (7,8))and all(z['materials'][i]==m for i,m in enumerate(g0['materials'])if i!=4) and z['nodes']==g0['nodes'] and z['images']==g0['images'] and z['textures']==g0['textures']
for i in (7,8):
 a=z['meshes'][i]['primitives'][0];o=g0['meshes'][i]['primitives'][0];assert {k:v for k,v in a['attributes'].items()if k!='COLOR_0'}==o['attributes']and a['indices']==o['indices']
r={'scope':'Two attached original physical ears fixed color-only neutral appearance. Skin/optics/geometry unchanged, no dynamic relighting.',
'oldGlbSha256':hashlib.sha256(raw).hexdigest(),'newGlbSha256':hashlib.sha256(out).hexdigest(),'allOldAccessorsAndBinaryPrefixExact':len(g0['accessors']),'newColorRowsPerEar':[len(colors[k])for k in ('right','left')],'allOtherMeshesMaterialsImagesExact':True}
(D/'continuous-ear-portable-receipt.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
