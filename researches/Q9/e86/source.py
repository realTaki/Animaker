from pathlib import Path
from collections import Counter,defaultdict
import json,hashlib,sys,struct,io,importlib.util
import numpy as np
from PIL import Image
D=Path(__file__).resolve().parent;R=Path('ANIMAKE_LOCAL_PATHS/e86/p001')
sys.path.insert(0,str(R/'base/qa'));from native_skin_palette import NativeGLB,refs
from posed_glb import PosedGLB
SOURCE={'Pilot':(R/'dist/pilot/anime-pilot.glb','debe36af559354a29572f48dccbe0bfddf70018e7152dc8594b22494dd884ede',4), 'PC':(Path('ANIMAKE_LOCAL_PATHS/e86/p017'),'00bef6f5b2e095a557ebab89c50f56a558ca7c3236210f55f67135c081292029',1),'Mobile':(Path('ANIMAKE_LOCAL_PATHS/e86/p016'),'ce64af4973f646e6acf4e0f6ec6d52d2977208df048ea4b6b07c84b5d5748a71',1)}
WILLOW=R/'dist/willow/willow-wardrobe.glb';ORIG=Path('ANIMAKE_LOCAL_PATHS/e86/p015')
H=lambda x:hashlib.sha256(x).hexdigest();S=lambda p:H(Path(p).read_bytes());digest=lambda x:H(np.ascontiguousarray(x).tobytes())
def J(p):return json.loads(Path(p).read_text())
def dump(p,v):
 with Path(p).open('x')as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')
def cfg():return J(D/'config.json')
def unpack(b):
 assert struct.unpack_from('<4sII',b)==(b'glTF',2,len(b));n,k=struct.unpack_from('<II',b,12);assert k==0x4e4f534a
 d=json.loads(b[20:20+n]);s,k=struct.unpack_from('<II',b,20+n);assert k==0x004e4942 and 28+n+s==len(b);return d,b[28+n:]
def inspect(role,b,expect=True):
 if expect:assert H(b)==SOURCE[role][1]
 d,bb=unpack(b);A=d['accessors'];V=d['bufferViews'];ac=Counter();vc=Counter()
 if role=='Pilot':
  g=NativeGLB(b)
  for o,k in refs(d):ac[o[k]]+=1
  for a in A:vc[a['bufferView']]+=1
  for im in d.get('images',[]):vc[im['bufferView']]+=1
 else:
  sp=importlib.util.spec_from_file_location('source61',ORIG);s=importlib.util.module_from_spec(sp);sp.loader.exec_module(s);s.inspect_layout(d,bb)
  for m in d['meshes']:
   for p in m['primitives']:
    ac.update(p['attributes'].values());ac[p['indices']]+=1
    for x in p.get('targets',[]):ac.update(x.values())
  for s in d['skins']:ac[s['inverseBindMatrices']]+=1
  for an in d['animations']:
   for s in an['samplers']:ac.update([s['input'],s['output']])
  def walk(x,key=''):
   if isinstance(x,dict):
    for k,v in x.items():yield from walk(v,k)
   elif isinstance(x,list):
    for v in x:yield from walk(v,key)
   elif key=='bufferView':yield x
  vc.update(walk(d))
 # Physical source buffer ranges all known zero alignment, no alias or
 # discarded unknown payload during future exact nonselected byte-preserving repack.
 length=d['buffers'][0]['byteLength'];assert len(d['buffers'])==1 and 0<=len(bb)-length<=3 and not any(bb[length:]);cur=0
 order=sorted(range(len(V)),key=lambda i:V[i].get('byteOffset',0))
 for vi in order:
  v=V[vi];o=v.get('byteOffset',0);n=v['byteLength'];assert 0<=o-cur<=3 and not any(bb[cur:o])and o+n<=length and v['buffer']==0;cur=o+n
 assert 0<=length-cur<=3 and not any(bb[cur:length])
 nodes=defaultdict(list)
 for i,n in enumerate(d['nodes']):
  if 'mesh'in n:nodes[n['mesh']].append(i)
 rows=[];data={}
 for mi,m in enumerate(d['meshes']):
  assert len(m['primitives'])==1 and len(nodes[mi])==1
  p=m['primitives'][0];mat=d['materials'][p['material']]if 'material'in p else {}
  assert mat.get('alphaMode','OPAQUE')=='OPAQUE'
  tt=[]
  cb=mat.get('pbrMetallicRoughness',{}).get('baseColorTexture')
  if cb:tt.append(('color',cb))
  if 'normalTexture'in mat:tt.append(('normal',mat['normalTexture']))
  if not tt:continue
  assert len(tt)==1;kind,t0=tt[0];assert set(t0)<={'index','texCoord','extensions','scale'}
  transform=t0.get('extensions',{}).get('KHR_texture_transform',{});assert not t0.get('extensions')or set(t0['extensions'])=={'KHR_texture_transform'}
  assert set(transform)<= {'offset','scale','rotation','texCoord'}
  uvset=transform.get('texCoord',t0.get('texCoord',0));u='TEXCOORD_'+str(uvset);a0=p['attributes'][u];a=A[a0];vi=a['bufferView'];v=V[vi]
  assert ac[a0]==vc[vi]==1 and a['type']=='VEC2'and not a.get('normalized',False) and a['componentType']==5126 and 'sparse'not in a and 'min'not in a and 'max'not in a
  assert a.get('byteOffset',0)==0 and v.get('byteStride',8)==8 and v.get('target')==34962 and v['byteLength']==a['count']*8
  o=v.get('byteOffset',0);x=np.frombuffer(bb,dtype='<f4',offset=o,count=a['count']*2).reshape(-1,2);assert np.isfinite(x).all() and x.min()>=0 and x.max()<=1
  ii=A[p['indices']];iv=V[ii['bufferView']];I=np.frombuffer(bb,dtype=np.dtype({5121:'u1',5123:'<u2',5125:'<u4'}[ii['componentType']]),offset=iv.get('byteOffset',0)+ii.get('byteOffset',0),count=ii['count']).astype(int).reshape(-1,3);assert I.max()<len(x)
  q=x.astype(float)[I];e=q[:,1]-q[:,0];f=q[:,2]-q[:,0];z=e[:,0]*f[:,1]-e[:,1]*f[:,0];eps=cfg()['sourceQual']['sourceUVOriginalDegenerateTwiceAreaEps']
  tex=d['textures'][t0['index']];img=d['images'][tex['source']];vv=V[img['bufferView']];oo=vv.get('byteOffset',0);raw=bb[oo:oo+vv['byteLength']];im=Image.open(io.BytesIO(raw));wh=im.size
  # Effective texel coordinate theoretical bound after affine transform
  rep=np.asarray(transform.get('scale',[1,1]),float);rot=float(transform.get('rotation',0));assert np.isfinite(rep).all()and np.isfinite(rot)
  Z=np.diag(wh)@np.array([[np.cos(rot),-np.sin(rot)],[np.sin(rot),np.cos(rot)]])@np.diag(rep)
  row={'nodeID':nodes[mi][0],'nodeName':d['nodes'][nodes[mi][0]].get('name',''),'meshID':mi,'accessorID':a0,'bufferViewID':vi,'uvSet':uvset,'attributeName':u,'loaderAttributeName':'uv'if uvset==0 else f'uv{uvset}','textureKind':kind,'originalMaterialID':p['material'],'originalMaterialName':mat.get('name',''),'originalTextureIndex':t0['index'],'originalImageIndex':tex['source'],'originalImageSHA256':H(raw),'originalImageWidthHeight':list(wh),'originalImageMode':im.mode,'originalTextureTransform':transform,'actualOriginalUVRawSHA256':H(x.tobytes()),'actualRawVertexCount':len(x),'actualOriginalNativeT':len(I),'actualWholeUVMinMax':[float(x.min()),float(x.max())],'actualOriginalSignedUVAreaCounts':{'positive':int((z>eps).sum()),'negative':int((z<-eps).sum()),'nearDegenerate':int((abs(z)<=eps).sum())},'theoreticalPerAxisTexelErrorU16':(np.abs(Z).sum(1)/(2*65535)).tolist(),'theoreticalPerAxisTexelErrorU8':(np.abs(Z).sum(1)/(2*255)).tolist(),'actualOriginalUVBytes':x.nbytes,'actualLogicalU16Bytes':len(x)*4,'actualLogicalU8Bytes':len(x)*2}
  rows.append(row);data[a0]=x
 assert len(rows)==SOURCE[role][2] and len(data)==len(rows)
 return d,bb,rows,data,order
