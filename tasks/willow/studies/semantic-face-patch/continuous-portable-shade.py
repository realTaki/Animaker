import os
#!/usr/bin/env python3
"""Portable standard glTF opaque fixed skin pigment from actual shade fit.
Append only seam-free skin TEXCOORD_0 and an original analytic PNG/material.
All old geometry/accessors, optical materials, embedded iris and old binary
prefix remain exact. This is baked source lighting/material, NOT dynamic
lighting, not physical shape change, never view-conditioned.
"""
from pathlib import Path
import json,struct,hashlib,io,copy,numpy as np
from PIL import Image
from scipy.special import expit
BASE=Path(__file__).resolve().parents[4];D=Path(os.environ.get('ANIMAKE_WILLOW_STUDY_DIR',str(BASE/'dist/face-semantic-study')))
source=D/'continuous-face-features.glb';receipt=D/'continuous-fixed-shade-receipt.json';raw=source.read_bytes();r=json.loads(receipt.read_text());assert hashlib.sha256(raw).hexdigest()==r['fixedGlbSha256']
def parse(raw):
 n,t=struct.unpack_from('<II',raw,12);assert t==0x4E4F534A
 j=json.loads(raw[20:20+n]);o=20+n;b,t=struct.unpack_from('<II',raw,o);assert t==0x004E4942
 return j,raw[o+8:o+8+b]
old,oldbuf=parse(raw);g=copy.deepcopy(old);buf=oldbuf
assert len(g['meshes'])==15 and len(g['buffers'])==1 and len(oldbuf)%4==0
p=g['meshes'][0]['primitives'][0];matid=p['material'];assert all(m['primitives'][0]['material']!=matid for m in g['meshes'][1:])
assert 'TEXCOORD_0'not in p['attributes'] and g['materials'][matid]['name']=='Fixed warm skin'
def arr(j,b,i):
 a=j['accessors'][i];v=j['bufferViews'][a['bufferView']];dt=np.dtype({5121:'<u1',5123:'<u2',5125:'<u4',5126:'<f4'}[a['componentType']]);c={'SCALAR':1,'VEC3':3,'VEC2':2}[a['type']]
 return np.ndarray((a['count'],c),dtype=dt,buffer=b,offset=v.get('byteOffset',0)+a.get('byteOffset',0),strides=(v.get('byteStride',c*dt.itemsize),dt.itemsize)).copy()
P=arr(g,buf,p['attributes']['POSITION']);I=arr(g,buf,p['indices']).reshape(-1,3)
# Field even in theta, so [0,π] angular fold is invariant at mirrored front
# and back. No wrapped seam across one true triangle. v linear world y.
# At exact crown theta undefined but field is uniformly lit, so valid u=0.
pp=P.astype(float);u=np.abs(np.arctan2(pp[:,0],pp[:,2]))/np.pi;y=175-(pp[:,1]-1.615)/(.414/350);v=np.clip((y-40)/300,0,1);uv=np.asarray(np.c_[u,v],dtype='<f4')
assert np.isfinite(uv).all()and uv.min()>=0 and uv.max()<=1
# The old world crown pole is the only coordinate with x=z=0.
# Ensure all triangles with significant folded UV angular span are in the
# fully lit upper domain, where the fold has no pigment seam.
uSpan=np.ptp(uv[I,0],axis=1);ymax=y[I].max(1);jump=uSpan>.25
assert not np.any(jump&(ymax>120)),np.flatnonzero(jump&(ymax>120))
b0=len(buf);buf+=uv.tobytes();g['bufferViews'].append({'buffer':0,'byteOffset':b0,'byteLength':uv.nbytes,'target':34962});g['accessors'].append({'bufferView':len(g['bufferViews'])-1,'componentType':5126,'count':len(uv),'type':'VEC2','min':uv.min(0).tolist(),'max':uv.max(0).tolist()});p['attributes']['TEXCOORD_0']=len(g['accessors'])-1
# Bake actual source-inferred numeric field (no image pixels copied).
# Use standard glTF top-left UV image mapping; color interpolation linear
# followed by sRGB encode, as exact prior display shader.
N=768;yy,xx=np.mgrid[:N,:N];th=(xx+.5)/N*np.pi;Y=40+(yy+.5)/N*300;c=np.array(r['coefficientsPx'])
upper=c[0]+c[1]*np.cos(th)+c[2]*np.cos(2*th)+c[3]*np.cos(3*th)
lower=c[4]+c[5]*np.cos(th)+c[6]*np.cos(2*th);prob=expit((Y-upper)/2.4)*expit((lower-Y)/2.4)
w=np.clip((prob-.35)/.30,0,1);w=w*w*(3-2*w)
def linear(x):
 x=np.asarray(x,float)/255;return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
C=linear(r['colorsRGB']['lit'])*(1-w[...,None])+linear(r['colorsRGB']['shade'])*w[...,None]
C=np.where(C<=.0031308,12.92*C,1.055*np.maximum(C,0)**(1/2.4)-.055);rgb=np.uint8(np.clip(np.round(C*255),0,255));img=io.BytesIO();Image.fromarray(rgb).save(img,format='PNG');texbytes=img.getvalue()
b0=len(buf);assert b0%4==0;buf+=texbytes;buf+=b'\0'*((-len(buf))%4)
g['bufferViews'].append({'buffer':0,'byteOffset':b0,'byteLength':len(texbytes)});g['images'].append({'bufferView':len(g['bufferViews'])-1,'mimeType':'image/png','name':'Original fixed semantic skin pigment'});g['samplers'].append({'magFilter':9729,'minFilter':9729,'wrapS':33071,'wrapT':33071});g['textures'].append({'sampler':len(g['samplers'])-1,'source':len(g['images'])-1})
# Same material index (skin only), all other materials directly unchanged.
g['materials'][matid]={'name':'Fixed semantic skin pigment (baked color, not dynamic light)','pbrMetallicRoughness':{'baseColorFactor':[1.,1.,1.,1.],'baseColorTexture':{'index':len(g['textures'])-1},'metallicFactor':0.,'roughnessFactor':1.},'alphaMode':'OPAQUE','extensions':{'KHR_materials_unlit':{}}}
assert 'KHR_materials_unlit'in g['extensionsUsed'];g['buffers'][0]['byteLength']=len(buf)
j=json.dumps(g,separators=(',',':')).encode();j+=b' '*((-len(j))%4)
b=struct.pack('<4sII',b'glTF',2,12+8+len(j)+8+len(buf))+struct.pack('<II',len(j),0x4E4F534A)+j+struct.pack('<II',len(buf),0x004E4942)+buf
path=D/'continuous-portable-shade.glb';path.write_bytes(b)
n,nb=parse(b);assert nb[:len(oldbuf)]==oldbuf and n['nodes']==old['nodes'] and n['accessors'][:len(old['accessors'])]==old['accessors'] and n['bufferViews'][:len(old['bufferViews'])]==old['bufferViews']
assert n['meshes'][1:]==old['meshes'][1:] and all(n['materials'][i]==m for i,m in enumerate(old['materials'])if i!=matid)
assert n['images'][:len(old['images'])]==old['images'] and n['textures'][:len(old['textures'])]==old['textures'] and n['samplers'][:len(old['samplers'])]==old['samplers']
assert np.array_equal(arr(n,nb,p['attributes']['TEXCOORD_0']),uv)
rr={'scope':'Opaque fixed skin pigment baked into ordinary glTF unlit material and original texture. NO geometry/normal/optics modification, no shader dependency, no camera-conditioned shape or dynamic light.',
'oldGlbSha256':hashlib.sha256(raw).hexdigest(),'newGlbSha256':hashlib.sha256(b).hexdigest(),'fieldReceiptSha256':hashlib.sha256(receipt.read_bytes()).hexdigest(),
'oldBinaryPrefixExact':True,'oldAllAccessorMetadataAndBytesExact':len(old['accessors']),'oldUnaffectedPrimitiveAndMaterialsExact':True,'oldIrisImageBytesExact':True,'skinAddedUVRows':len(uv),'skinUVSha256':hashlib.sha256(uv.tobytes()).hexdigest(),'skinTextureSize':[N,N],'skinTexturePngSha256':hashlib.sha256(texbytes).hexdigest(),'skinTexturePngBytes':len(texbytes),'maxFoldedUSpan':float(uSpan.max()),'trianglesLargeUSpan':int(jump.sum()),'largeSpanOutsideLitCrown':int((jump&(ymax>120)).sum())}
(D/'continuous-portable-shade-receipt.json').write_text(json.dumps(rr,indent=2)+'\n');print(rr)
