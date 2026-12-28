"""Fixed, artist-inspired portable pigments on the *same* actual G11 mesh.
No camera-dependent materials, topology mutation or view-space paint.
Source palette is measured from actual Willow turntable rasters.
"""
import struct,json,hashlib,io,sys
from pathlib import Path
import numpy as np
from PIL import Image
P=Path(__file__).resolve().parent.parent;D=P/'dist';O=P/'observations';id=sys.argv[1] if len(sys.argv)>1 else 'G11'
src=D/f'willow-segmented-{id}.glb';raw=src.read_bytes();magic,version,sz=struct.unpack_from('<4sII',raw);assert magic==b'glTF' and sz==len(raw) and version==2
jlen,kind=struct.unpack_from('<II',raw,12);assert kind==0x4E4F534A
j=json.loads(raw[20:20+jlen]);off=20+jlen;blen,bkind=struct.unpack_from('<II',raw,off);assert bkind==0x004E4942
oldbin=raw[off+8:off+8+blen];bin=bytearray(oldbin);oldj=json.loads(json.dumps(j))
groom=json.loads((D/f'groom-{id}.json').read_text());families={m['name']:m['family'] for m in groom['meshes']}
# Actual pale blonde base and shadow/highlight from real user source crops.
samples=[]
for k,pts in [(239,[(186,122),(274,122),(378,158),(106,278),(449,504),(300,199),(325,203)]),(379,[(220,125),(304,155),(270,270),(319,380),(220,536),(425,470),(164,600),(157,459)])]:
 a=np.array(Image.open(O/f'head-f{k}-crop.png').convert('RGB'))
 for x,y in pts:samples.append({'frame':k,'x':x,'y':y,'rgb':np.median(a[y-3:y+4,x-3:x+4].reshape(-1,3),0).astype(int).tolist()})
base=np.median([S['rgb'] for S in samples],axis=0)/255
shadow=np.array([218,197,173])/255;hi=np.array([255,248,230])/255;ink=np.array([128,100,80])/255
def smooth(a,b,x):
 t=np.clip((x-a)/(b-a),0,1);return t*t*(3-2*t)
def tex(family,flip):
 w,h=256,512
 u,v=np.meshgrid((np.arange(w)+.5)/w,(np.arange(h)+.5)/h)
 if flip:u=1-u
 center={'bangs':.27,'temples':.26,'rear-length':.20,'inner':.19,'side-length':.24,'cowlick':.45}[family]
 ph=0.75 if flip else .12
 # Warm fixed shading is tied to each blade's own coordinates.
 edge=smooth(.7,.98,u);root=.14*(1-smooth(.015,.19,v));tip=.09*smooth(.82,1,v)
 strength=.60*edge+root+tip+(.18 if family=='inner' else 0.)
 rgb=base+(shadow-base)*strength[:,:,None]
 # Broken, gently sweeping pale highlights, inspired by actual source pigment.
 zig=np.abs((u*4+ph)%1-.5)-.25
 c=center+.021*np.sin(2*np.pi*u+ph)+.008*zig
 band=(1-smooth(.011,.04,np.abs(v-c)))*smooth(.10,.23,u)*(1-smooth(.76,.93,u))
 spark=(.81+.19*np.cos(np.pi*(u*6+ph)))*band
 if family=='inner':spark*=.38
 if family in ['rear-length','side-length']:
    lo=.68+.03*np.sin(2*np.pi*u+ph)
    spark=np.maximum(spark,.32*(1-smooth(.012,.038,np.abs(v-lo)))*smooth(.2,.36,u)*(1-smooth(.61,.81,u)))
 rgb=rgb+(hi-rgb)*spark[:,:,None]
 # Fine source-like warm hair-edge pigment, restrained near the shared crown
 # so physically tied seams do not become dark wide artificial stripes.
 dark=(1-smooth(.001,.011,np.minimum(u,1-u)))*smooth(.10,.32,v)
 dark*=np.where(u>.5,.66,.40)
 rgb=rgb+(ink-rgb)*dark[:,:,None]
 a=(np.clip(rgb,0,1)*255+.5).astype(np.uint8);buf=io.BytesIO();Image.fromarray(a).save(buf,format='PNG',optimize=True)
 return buf.getvalue()
def append_buffer(data):
 while len(bin)%4:bin.append(0)
 o=len(bin);bin.extend(data);idx=len(j['bufferViews']);j['bufferViews'].append({'buffer':0,'byteOffset':o,'byteLength':len(data)});return idx
j.setdefault('images',[]);j.setdefault('textures',[]);j.setdefault('samplers',[]);j.setdefault('materials',[])
samp=len(j['samplers']);j['samplers'].append({'magFilter':9729,'minFilter':9987,'wrapS':33071,'wrapT':33071});matmap={}
for i,node in enumerate(j['nodes']):
 if 'mesh' not in node:continue
 m=j['meshes'][node['mesh']];name=node.get('extras',{}).get('originalName',node.get('name',m.get('name','')))
 fam=families.get(name)
 if fam is None:raise ValueError('Name missing source semantic '+name)
 flip=bool(i%2);key=(fam,flip)
 if key not in matmap:
   img=tex(fam,flip);bv=append_buffer(img);ix=len(j['images']);j['images'].append({'mimeType':'image/png','bufferView':bv,'name':f'Willow fixed {fam} {int(flip)}'})
   ti=len(j['textures']);j['textures'].append({'sampler':samp,'source':ix})
   mi=len(j['materials']);j['materials'].append({'name':f'Willow fixed pigment {fam} {int(flip)}','pbrMetallicRoughness':{'baseColorTexture':{'index':ti},'metallicFactor':0.,'roughnessFactor':1.},'extensions':{'KHR_materials_unlit':{}},'doubleSided':False})
   matmap[key]=mi
 for prim in m['primitives']:
   # Keep original COLOR bytes/accessors in the file for integrity; the fixed
   # texture takes over color, so original PBR vertex pigment is not multiplied.
   prim['attributes'].pop('COLOR_0',None);prim['material']=matmap[key]
j.setdefault('extensionsUsed',[])
if 'KHR_materials_unlit' not in j['extensionsUsed']:j['extensionsUsed'].append('KHR_materials_unlit')
j.setdefault('extensionsRequired',[])
if 'KHR_materials_unlit' not in j['extensionsRequired']:j['extensionsRequired'].append('KHR_materials_unlit')
while len(bin)%4:bin.append(0)
j['buffers'][0]['byteLength']=len(bin)
assert bytes(bin[:len(oldbin)])==oldbin
for oi,ni in zip(oldj['meshes'],j['meshes']):
 for a,b in zip(oi['primitives'],ni['primitives']):
  for k in ['POSITION','NORMAL','TEXCOORD_0']:assert a['attributes'][k]==b['attributes'][k]
  assert a['indices']==b['indices']
assert j['accessors']==oldj['accessors'] and j['nodes']==oldj['nodes']
js=json.dumps(j,separators=(',',':')).encode();js+=b' '*((-len(js))%4)
out=struct.pack('<4sII',b'glTF',2,12+8+len(js)+8+len(bin))+struct.pack('<II',len(js),0x4E4F534A)+js+struct.pack('<II',len(bin),0x004E4942)+bin
p=D/f'willow-segmented-{id}-fixed-pigment.glb';p.write_bytes(out)
rec={'actual_geometry_glb_sha256':hashlib.sha256(raw).hexdigest(),'fixed_pigment_glb_sha256':hashlib.sha256(out).hexdigest(),'bytes':len(out),'primitive_count':sum(len(m['primitives'])for m in j['meshes']),'actual_original_binary_prefix_exact':True,'all_original_accessors_nodes_position_normal_indices_UV_exact':True,'textures':len(matmap),'sampled_source_palette':samples,'median_base_rgb':(base*255).tolist(),'shadow_rgb':(shadow*255).tolist(),'highlight_rgb':(hi*255).tolist(),'method':'Opaque local KHR_materials_unlit texture. No view input or geometry mutation. Narrow fixed pigment accents; unchanged clay/ID render retained for actual shape judgment.'}
(D/f'{id}-pigment-receipt.json').write_text(json.dumps(rec,indent=2)+'\n');print(rec['fixed_pigment_glb_sha256'],len(out),len(matmap))
