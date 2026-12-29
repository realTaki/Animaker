from pathlib import Path
import sys,struct,hashlib,json,time,math,collections
import numpy as np
from scipy.spatial.transform import Rotation
from PIL import Image
D=Path(__file__).parent;R=Path(sys.argv[1]);mode=sys.argv[2];out=D/'stage'/('head-art.glb' if mode=='head-art' else 'head-neutral.glb' if mode=='head' else 'pilot-art.glb' if mode=='art' else 'pilot-round2.glb')
t0=time.monotonic();sha=lambda x:hashlib.sha256(x).hexdigest()
bodyfile=D/'stage/body-third.json';body=json.loads(bodyfile.read_text());head=json.loads((D/'stage/head.json').read_text());bones=body['bones'];names={q['name']:i for i,q in enumerate(bones)}
meshes=[]
skinTone=np.array([.95,.70,.585])
def normalize(n):return n/np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-20)
def compact(q):
 p=np.asarray(q['P'],np.float32).reshape(-1,3);f=np.asarray(q['I'],int).reshape(-1,3)
 valid=(np.linalg.norm(np.cross(p[f[:,1]]-p[f[:,0]],p[f[:,2]]-p[f[:,0]]),axis=1)>1e-12)&(f[:,0]!=f[:,1])&(f[:,0]!=f[:,2])&(f[:,1]!=f[:,2])
 q['removedDegenerateTri']=int((~valid).sum());f=f[valid]
 if not len(f):return
 n=np.asarray(q['N'],float).reshape(-1,3);u=np.asarray(q['UV'],float).reshape(-1,2);c=np.asarray(q['C'],float).reshape(len(p),-1)[:,:3]
 # Retain source native authored corner normals, if zero only explicitly repair from physical incident facets.
 nn=np.linalg.norm(n,axis=1);bad=nn<1e-9
 if bad.any():
  n0=np.zeros_like(p);cross=np.cross(p[f[:,1]]-p[f[:,0]],p[f[:,2]]-p[f[:,0]])
  for k in range(3):np.add.at(n0,f[:,k],cross)
  n[bad]=n0[bad]
 n=normalize(n)
 if 'jointNames' in q:
  jw=np.asarray(q['JW'],float);j0=np.array([names[x]for x in q['jointNames']],np.uint16)
  j=np.zeros((len(p),4),np.uint16);w=np.zeros((len(p),4),float);j[:,:len(j0)]=j0[None];w[:,:len(j0)]=jw
 else:j=np.asarray(q['J'],np.uint16).reshape(-1,4);w=np.asarray(q['W'],float).reshape(-1,4)
 # Merge exact repeated native joint slots, preserve weight distribution and normalized native GLB requirement.
 for i in range(len(w)):
  z=collections.defaultdict(float)
  for k in range(4):
   if w[i,k]>0:z[int(j[i,k])]+=w[i,k]
  j[i]=0;w[i]=0
  for k,(b,v)in enumerate(z.items()):j[i,k]=b;w[i,k]=v
  if sum(w[i])<=1e-20:j[i,0]=names['Head'];w[i,0]=1
  else:w[i]/=sum(w[i])
 ids=np.unique(f);rev=np.full(len(p),-1,int);rev[ids]=np.arange(len(ids));f=rev[f]
 rec={**{k:v for k,v in q.items()if k not in ['P','N','UV','C','I','J','W','JW','morph']},'P':p[ids],'N':n[ids].astype(np.float32),'UV':u[ids].astype(np.float32),'C':np.clip(c[ids],0,1).astype(np.float32),'I':f.astype(np.uint32),'J':j[ids],'W':w[ids].astype(np.float32),'morph':{k:np.asarray(v,np.float32)[ids]for k,v in q.get('morph',{}).items()},'sourceVertices':len(p)}
 meshes.append(rec)
for q in head['meshes']:
 if q['name'].startswith('Neck ·'):
  q['material']='SkinFlat';q['C']=np.tile([.938,.701,.593],(len(q['P']),1)).tolist()
 compact(q)
if mode not in ('head','head-art'):
 for m in body['meshes']:
  group=m['name'];inv=body['inventory'][group];indices=np.asarray(m['I'],int).reshape(-1,3);p=np.asarray(m['P']).reshape(-1,3);uv=np.asarray(m['UV']).reshape(-1,2);c=np.asarray(m['C']).reshape(-1,4)
  for i,record in enumerate(inv):
   f=indices[record['start']//3:record['stop']//3]
   if not len(f):continue
   ids=np.unique(f);rev=np.full(len(p),-1,int);rev[ids]=np.arange(len(ids));nom='Body' if group.startswith('Torso') and i<4 else 'Glove' if group.startswith('Torso') and i>=len(inv)-4 else 'Top' if group.startswith('Torso') else group.split(' · ')[0]
   material='BodyMat'
   # texture fields are used only on legitimate source atlas UVs, never the negative 'plain' sentinel or authored non-texture offsets.
   if (uv[ids]>=0).all()and(uv[ids]<=1.001).all():
    if group.startswith('Long coat'):material='CoatDark' if i==22 else 'CoatAtlas'
    if group.startswith(('Trousers','Boots','Utility')):material='LegAtlas'
   q={k:np.asarray(m[k]).reshape(len(p),-1)[ids].tolist()for k in ['P','N','UV','C','J','W']}
   if material=='LegAtlas':q['C']=np.ones((len(ids),3)).tolist()
   if material=='CoatDark':q['C']=np.ones((len(ids),3)).tolist()
   q.update(name=f'{nom} · {i+1:02}',I=rev[f].tolist(),material=material,morph={},metadata={'sourceGroup':group,'sourceStamp':i,'sourceTriangleCount':len(f)})
   compact(q)
 if (D/'stage/hair.json').exists():
  for q in json.loads((D/'stage/hair.json').read_text())['meshes']:compact(q)
 if (D/'stage/details.json').exists():
  for q in json.loads((D/'stage/details.json').read_text())['meshes']:compact(q)
# Image preparation: convert actual original source coat control atlas into fixed portable albedo; don't pretend it was directly RGB.
coat=np.array(Image.open(R/'tasks/pilot/texture/coat.png').convert('RGB'),np.float32)/255.;fold=np.clip((coat[:,:,0]-.43)/.14,0,1);depth=coat[:,:,1];seam=np.clip((coat[:,:,2]-.43)/.14,0,1)
light=np.array([1.,1.,1.]);shade=(1-depth[:,:,None])*np.array([.91,.93,.97])+depth[:,:,None]*np.array([.80,.82,.88])
albedo=light*(1-fold[:,:,None])+shade*fold[:,:,None];albedo=albedo*(1-seam[:,:,None])+np.array([.53,.57,.67])*seam[:,:,None]
dark=np.array([.15,.18,.23])*(1-seam[:,:,None])+np.array([.82,.84,.89])*seam[:,:,None]
Image.fromarray(np.uint8(np.clip(albedo,0,1)*255)).save(D/'stage/coat-portable.png')
Image.fromarray(np.uint8(np.clip(dark,0,1)*255)).save(D/'stage/coat-dark-portable.png')
legs=np.array(Image.open(R/'tasks/pilot/texture/legs.png').convert('RGBA'),float)/255.;rgb=legs[:,:,:3]*legs[:,:,3:]+np.array([.18,.20,.25])*(1-legs[:,:,3:]);Image.fromarray(np.uint8(rgb*255)).save(D/'stage/legs-portable.png')
b=bytearray();views=[];access=[];nodes=[];msh=[];images=[];textures=[];mats=[]
def rawview(data,target=None):
 start=len(b);v={'buffer':0,'byteOffset':start,'byteLength':len(data)}
 if target:v['target']=target
 views.append(v);b.extend(data);b.extend(b'\0'*((-len(b))%4));return len(views)-1
def ac(a,typ=None,target=None,mm=False):
 a=np.asarray(a)
 assert np.isfinite(a).all()
 if a.dtype==np.uint32:component=5125
 elif a.dtype==np.uint16:component=5123
 else:a=a.astype(np.float32);component=5126
 if typ is None:typ='SCALAR'if a.ndim==1 else'VEC'+str(a.shape[1])
 q={'bufferView':rawview(a.tobytes(),target),'componentType':component,'count':len(a),'type':typ}
 if mm:q.update(min=np.asarray(a.min(0)).reshape(-1).tolist(),max=np.asarray(a.max(0)).reshape(-1).tolist())
 access.append(q);return len(access)-1
def tex(path):
 images.append({'bufferView':rawview(path.read_bytes()),'mimeType':'image/png','name':path.name});textures.append({'source':len(images)-1,'sampler':0});return len(textures)-1
matidx={}
for name,path,unlit,alphatest,dbl in [('HeadAtlas',D/'stage/pilot-head-albedo.png',True,True,False),('Ink',None,True,False,True),('SkinFlat',None,True,False,False),('BodyMat',None,False,False,True),('CoatAtlas',D/'stage/coat-portable.png',False,False,True),('CoatDark',D/'stage/coat-dark-portable.png',False,False,True),('LegAtlas',D/'stage/legs-portable.png',False,False,True),('HairMat',None,False,False,False)]:
 pbr={'baseColorFactor':[1,1,1,1],'metallicFactor':0,'roughnessFactor':.89}
 if path:pbr['baseColorTexture']={'index':tex(path)}
 q={'name':name,'pbrMetallicRoughness':pbr,'doubleSided':dbl}
 if unlit:q['extensions']={'KHR_materials_unlit':{}}
 if alphatest:q.update(alphaMode='MASK',alphaCutoff=.5)
 matidx[name]=len(mats);mats.append(q)
roots=[]
for i,q in enumerate(bones):
 n={'name':q['name'],'translation':q['translation'],'rotation':q['rotation'],'scale':q['scale']}
 if q['parent'] is None:roots.append(i)
 ch=[j for j,s in enumerate(bones)if s['parent']==i]
 if ch:n['children']=ch
 nodes.append(n)
skin={'name':'Pilot measured rest rig','joints':list(range(len(bones))),'inverseBindMatrices':ac(np.array([q['inverseBind']for q in bones]),'MAT4'),'skeleton':names['root']}
records=[];morph_nodes={}
for q in meshes:
 uv=q['UV'].copy();uv[:,1]=1-uv[:,1]  # source bottom-up coordinates -> glTF top-down; source inputs preserved in authoring
 attrs={k:ac(q[l],target=34962,mm=(k=='POSITION')) for k,l in [('POSITION','P'),('NORMAL','N'),('COLOR_0','C'),('JOINTS_0','J'),('WEIGHTS_0','W')]}
 attrs['TEXCOORD_0']=ac(uv,target=34962)
 pr={'attributes':attrs,'indices':ac(q['I'].ravel(),target=34963),'material':matidx[q['material']],'mode':4}
 mm={'name':q['name'],'primitives':[pr],'extras':{'semanticPart':q['name'],'sourceMetadata':q.get('metadata',{}),'removedDegenerateTriangles':q['removedDegenerateTri']}}
 if q['morph']:
  keys=list(q['morph']);pr['targets']=[{'POSITION':ac(q['morph'][k],target=34962)}for k in keys];mm['weights']=[0]*len(keys);mm['extras']['targetNames']=keys
  morph_nodes[len(nodes)]=keys
 nodes.append({'name':q['name'],'mesh':len(msh),'skin':0});roots.append(len(nodes)-1);msh.append(mm)
 records.append({'name':q['name'],'V':len(q['P']),'T':len(q['I']),'removedDegenerate':q['removedDegenerateTri'],'material':q['material'],'morphs':list(q['morph']),'P/I/UV/J/W_sha':[sha(q[k].tobytes())for k in ['P','I','UV','J','W']]})
animations=[]
def clip(name,period,tracks=[],morph=None):
 ts=np.linspace(0,period,5,dtype=np.float32);ti=ac(ts,mm=True);samplers=[];channels=[]
 for bone,axis,angles in tracks:
  j=names[bone];bn=bones[j];parent=bones[bn['parent']]if bn['parent'] is not None else None
  localaxis=Rotation.from_quat(parent['worldRotation']).inv().apply(axis)if parent else np.array(axis,float)
  # world rest axis to parent-local; delta premultiplies true local rest quaternion.
  localaxis=normalize(np.array(localaxis,float));rot=Rotation.from_rotvec(np.radians(angles)[:,None]*localaxis)*Rotation.from_quat(bn['rotation'])
  val=rot.as_quat();samplers.append({'input':ti,'output':ac(val),'interpolation':'LINEAR'});channels.append({'sampler':len(samplers)-1,'target':{'node':j,'path':'rotation'}})
 if morph:
  for j,keys in morph_nodes.items():
   if not any(k in morph for k in keys):continue
   val=np.array([[morph.get(k,[0]*5)[i]for k in keys]for i in range(5)],np.float32).ravel()
   samplers.append({'input':ti,'output':ac(val),'interpolation':'LINEAR'});channels.append({'sampler':len(samplers)-1,'target':{'node':j,'path':'weights'}})
 if channels:animations.append({'name':name,'samplers':samplers,'channels':channels})
clip('Blink',1,morph={'Blink':[0,.5,1,.5,0]})
clip('MouthOpen',1,morph={'MouthOpen':[0,.5,1,.5,0]})
clip('HeadTurn',2,[('Head',[0,1,0],[0,18,0,-18,0])])
if mode not in ('head','head-art'):
 track=[('Head',[0,1,0],[0,10,0,-10,0]),('spine_03',[1,0,0],[0,3,0,-2,0])]
 for suffix,s in [('l',1),('r',-1)]:
  track.extend([('upperarm_'+suffix,[0,0,1],[0,-s*10,0,s*6,0]),('lowerarm_'+suffix,[1,0,0],[0,15,0,6,0]),('thigh_'+suffix,[1,0,0],[0,s*15,0,-s*15,0]),('calf_'+suffix,[1,0,0],[0,7,0,12,0])])
 for k in ['NewHairR_0','NewHairL_0']:
  if k in names:track.append((k,[1,0,0],[0,4,0,-3,0]))
 clip('NativeMotionStress',2,track)
obj={'asset':{'version':'2.0','generator':'Animake Pilot practical round2 native components'},'scene':0,'scenes':[{'nodes':roots}],'nodes':nodes,'meshes':msh,'skins':[skin],'materials':mats,'images':images,'textures':textures,'samplers':[{'magFilter':9729,'minFilter':9987,'wrapS':33071,'wrapT':33071}],'animations':animations,'extensionsUsed':['KHR_materials_unlit'],'buffers':[{'byteLength':len(b)}],'bufferViews':views,'accessors':access}
js=json.dumps(obj,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode();js+=b' '*((-len(js))%4);val=b'glTF'+struct.pack('<II',2,12+8+len(js)+8+len(b))+struct.pack('<I4s',len(js),b'JSON')+js+struct.pack('<I4s',len(b),b'BIN\x00')+b
out.write_bytes(val);rec={'nativeSHA':sha(val),'mode':mode,'V':sum(x['V']for x in records),'T':sum(x['T']for x in records),'meshes':records,'jointCount':len(bones),'animations':[x['name']for x in animations],'runtimeSecs':time.monotonic()-t0,'clockUTC':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
(D/'stage'/('head-art-native-receipt.json'if mode=='head-art'else 'head-native-receipt.json'if mode=='head'else 'art-native-receipt.json'if mode=='art'else 'native-receipt.json')).write_text(json.dumps(rec,indent=2));print('GLB',out.name,rec['nativeSHA'],rec['V'],rec['T'],len(records),'joints',len(bones),rec['animations'],rec['runtimeSecs'],flush=True)
