"""Append-only source role GLB; fixed low hair P/I/native attributes, one shared atlas per arm."""
from common import *
z=np.load(D/'target-private.npz');ids=z['source_vertex_ids'];F=z['F'];uvb=np.load(D/'bake-private.npz')['UV_B'];res=json.loads((D/'bake-result.json').read_text())
assert harr(uvb)==res['UV_B_sha']
j0,b0,n0,p0,a0,f0,im=source();assert n0['skin']==3 and not p0.get('targets')
def write_arm(k):
 j,b,n,p,a,oldF,_=source();buf=bytearray(b)
 def append(data,target=None):
  while len(buf)%4:buf.append(0)
  off=len(buf);buf.extend(data);v=dict(buffer=0,byteOffset=off,byteLength=len(data));v.update({'target':target}if target else {})
  j['bufferViews'].append(v);return len(j['bufferViews'])-1
 def add(v,target,typ,cc):
  v=np.ascontiguousarray(v);iv=append(v.tobytes(),target);ac=dict(bufferView=iv,componentType=cc,count=len(v),type=typ)
  if typ=='VEC3' and target==34962:ac.update(min=v.min(0).tolist(),max=v.max(0).tolist())
  j['accessors'].append(ac);return len(j['accessors'])-1
 for name,x in a.items():
  old=j['accessors'][p['attributes'][name]]
  v=uvb if name=='TEXCOORD_1' and k!='A' else x[ids]
  p['attributes'][name]=add(v,34962,old['type'],old['componentType'])
 old=j['accessors'][p['indices']];dtype={5123:np.uint16,5125:np.uint32}[old['componentType']]
 p['indices']=add(F.astype(dtype).reshape(-1,1),34963,'SCALAR',old['componentType'])
 mat=copy.deepcopy(j['materials'][p['material']]);t=copy.deepcopy(j['textures'][mat['pbrMetallicRoughness']['baseColorTexture']['index']])
 image_path=D/f'{k}-atlas-private.png';assert sha(image_path)==res['atlasSHA256'][k]
 j['images'].append({'name':f'Q9/e7 Hair same 1024 budget {k}','mimeType':'image/png','bufferView':append(image_path.read_bytes())});t['source']=len(j['images'])-1;j['textures'].append(t)
 mat['pbrMetallicRoughness']['baseColorTexture']['index']=len(j['textures'])-1;j['materials'].append(mat);p['material']=len(j['materials'])-1
 j['buffers'][0]['byteLength']=len(buf)
 js=json.dumps(j,separators=(',',':'),allow_nan=False).encode();js+=b' '*((-len(js))%4);buf.extend(b'\0'*((-len(buf))%4))
 out=D/f'{k}-actual.glb';out.write_bytes(struct.pack('<4sII',b'glTF',2,28+len(js)+len(buf))+struct.pack('<I4s',len(js),b'JSON')+js+struct.pack('<I4s',len(buf),b'BIN\0')+buf)
 return out
def decoded(path):
 j,b=read(path);n=next(x for x in j['nodes']if x.get('name')=='Hair');p=j['meshes'][n['mesh']]['primitives'][0];a={k:acc(j,b,v)for k,v in p['attributes'].items()};f=acc(j,b,p['indices']).reshape(-1,3)
 return j,b,n,p,a,f
rec={}
for k in 'ABC':
 path=write_arm(k);j,b,n,p,a,f=decoded(path)
 assert n==n0 and b[:len(b0)]==b0 and np.array_equal(F,f)
 assert all(np.array_equal(x,uvb if name=='TEXCOORD_1' and k!='A' else a0[name][ids])for name,x in a.items())
 for name in ('nodes','animations','skins','scenes','scene','samplers'):assert j.get(name)==j0.get(name)
 for v,old in [('accessors',j0['accessors']),('bufferViews',j0['bufferViews']),('materials',j0['materials']),('textures',j0['textures']),('images',j0['images'])]:assert j[v][:len(old)]==old
 assert all(m==old for i,(m,old)in enumerate(zip(j['meshes'],j0['meshes']))if i!=n['mesh'])
 assert j['materials'][p['material']]['name']==j0['materials'][p0['material']]['name']
 texture=j['textures'][j['materials'][p['material']]['pbrMetallicRoughness']['baseColorTexture']['index']];iv=j['bufferViews'][j['images'][texture['source']]['bufferView']]
 actual=b[iv['byteOffset']:iv['byteOffset']+iv['byteLength']];assert hashlib.sha256(actual).hexdigest()==res['atlasSHA256'][k]
 rec[k]={'sha256':sha(path),'bytes':path.stat().st_size,'actualV':len(a['POSITION']),'actualT':len(f),'actualAttributes':{v:harr(x)for v,x in a.items()},'actualIndexSHA':harr(f),'sourcePrefixExact':True,'otherSceneExact':True,'actualTextureSHA':hashlib.sha256(actual).hexdigest()}
 print(k,rec[k]['sha256'],flush=True)
# Native standard glTF evaluator verifies actual skin at one fixed motion sample and rest.
poses=[{'clip':None,'time':0.},{'clip':'Idle_Loop','time':1.7}]
motion=[]
ref=PosedGLB(SOURCE)
for pose in poses:
 s=ref.parts(only=['Hair'],**pose)[0].points[ids]
 rows={}
 for k in 'ABC':
  p=PosedGLB(D/f'{k}-actual.glb').parts(only=['Hair'],**pose)[0];assert np.array_equal(p.triangles,F)
  rows[k]={'worldPositionSHA':harr(p.points),'maxDifferenceSourceRetainedM':float(np.abs(p.points-s).max())}
  assert np.array_equal(p.points,s)
 motion.append({'pose':pose,'readback':rows})
out={'scope':'joint candidate freeze before evaluation of held source/target RGB and geometry; append-only ordinary GLB, actual P/I/N/skin/weights/custom attrs same fixed low; other scene/material roster unchanged (one new texture/material clone only per arm).','targetFreezeSHA':sha(D/'target-freeze.json'),'bakeResultSHA':sha(D/'bake-result.json'),'actualArms':rec,'nativeReadbackMotion':motion,'foldDegenerateCaveat':'Collapsed geometric tapered tips already exist on source; target study reduction is not art/physical-production gate; all texture arms exact same geometry and actual UV painted charts noncollapsed.'}
(D/'candidate-freeze.json').write_text(json.dumps(out,indent=2)+'\n')
print('joint freeze',sha(D/'candidate-freeze.json'),flush=True)
