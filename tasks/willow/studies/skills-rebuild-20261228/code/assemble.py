"""Compose newly reconstructed film head and newly authored body/hair as a native skinned GLB.
All new physical coordinates in metres; source face geometry is current generic tool output,
not the previous role mesh. The skin seam uses actual exported head neck vertices."""
from pathlib import Path
import struct,json,hashlib,math,numpy as np
D=Path(__file__).resolve().parents[1]; O=D/'output'; inp=O/'head/head-ears.glb'
raw=inp.read_bytes();_,_,_=struct.unpack_from('<4sII',raw);jl,jt=struct.unpack_from('<I4s',raw,12);doc=json.loads(raw[20:20+jl]);off=28+jl;buf=bytearray(raw[off:])
assert raw[off-4:off]==b'BIN\0'
def read(idx):
 a=doc['accessors'][idx];v=doc['bufferViews'][a['bufferView']];dt={5126:'<f4',5125:'<u4',5123:'<u2',5121:'u1'}[a['componentType']];n={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}[a['type']];return np.frombuffer(buf,dtype=dt,count=a['count']*n,offset=v.get('byteOffset',0)+a.get('byteOffset',0)).copy().reshape(-1,n)
def append(a,typ,target=None,minimum=False):
 a=np.ascontiguousarray(a);d=a.tobytes();pad=(-len(buf))%4;buf.extend(b'\0'*pad);offset=len(buf);buf.extend(d)
 vi=len(doc['bufferViews']);view={'buffer':0,'byteOffset':offset,'byteLength':len(d)}
 if target:view['target']=target
 doc['bufferViews'].append(view)
 n=1 if typ=='SCALAR'else a.shape[1]
 ac={'bufferView':vi,'componentType':{'<f4':5126,'<u4':5125,'<u2':5123,'|u1':5121}[a.dtype.str],'count':a.size//n,'type':typ}
 if minimum:
  ac['min']=np.min(a.reshape(-1,n),axis=0).astype(float).tolist();ac['max']=np.max(a.reshape(-1,n),axis=0).astype(float).tolist()
 ix=len(doc['accessors']);doc['accessors'].append(ac);return ix
# Physical root coordinates; named humanoid joints use the actual design rest stations.
bones=[
 ('root',None,[0,0,0]),('hips','root',[0,.989,-.005]),('spine','hips',[0,1.115,-.009]),('chest','spine',[0,1.306,-.010]),('head','chest',[0,1.4087,-.014]),
 ('upperarmR','chest',[-.121,1.344,-.008]),('lowerarmR','upperarmR',[-.200,1.092,.010]),('handR','lowerarmR',[-.275,.942,.008]),
 ('upperarmL','chest',[.121,1.344,-.008]),('lowerarmL','upperarmL',[.200,1.092,.010]),('handL','lowerarmL',[.275,.942,.008]),
 ('thighR','hips',[-.080,.902,-.001]),('calfR','thighR',[-.096,.605,.008]),('footR','calfR',[-.119,.116,-.003]),
 ('thighL','hips',[.080,.902,-.001]),('calfL','thighL',[.096,.605,.008]),('footL','calfL',[.119,.116,-.003]),
 ('coatR','hips',[-.125,1.10,-.040]),('coatL','hips',[.125,1.10,-.040])]
joint={b[0]:i for i,b in enumerate(bones)}
world={b[0]:np.array(b[2],float)for b in bones}
headnodes=list(doc['scenes'][doc.get('scene',0)]['nodes']);assert len(headnodes)==4
nodes=doc['nodes'];baseJ=len(nodes)
for name,parent,p in bones:
 local=world[name]-(world[parent]if parent else 0)
 nodes.append({'name':name+'_joint','translation':local.tolist(),'children':[]})
for name,parent,p in bones:
 if parent:nodes[baseJ+joint[parent]]['children'].append(baseJ+joint[name])
for x in nodes:
 if x.get('children')==[]:x.pop('children')
inv=[]
for name,_,_ in bones:
 m=np.eye(4,dtype='f4');m[:3,3]=-world[name];inv.append(m.T.ravel())
inverse=append(np.array(inv,dtype='<f4'),'MAT4');doc['skins']=[{'name':'Willow native rest skeleton','joints':[baseJ+i for i in range(len(bones))],'inverseBindMatrices':inverse,'skeleton':baseJ}]
def smooth(a,b,y):
 t=np.clip((y-a)/(b-a),0,1);return t*t*(3-2*t)
def weights(pos,kind,name):
 y=pos[:,1];n=len(y);J=np.zeros((n,4),dtype='<u2');W=np.zeros((n,4),dtype='<f4')
 def pair(a,b,t):
  t=np.broadcast_to(np.asarray(t,float),n)
  J[:,0]=joint[a];J[:,1]=joint[b];W[:,0]=1-t;W[:,1]=t
 if kind=='head':pair('head','head',0)
 elif kind=='chest':
  pair('chest','head',smooth(1.373,1.4085,y))
 elif kind=='torso':pair('hips','chest',smooth(1.04,1.25,y))
 elif kind=='hips':pair('hips','spine',0)
 elif kind.startswith('arm'):
  s=kind[-1];pair('lowerarm'+s,'upperarm'+s,smooth(1.055,1.12,y))
 elif kind.startswith('leg'):
  s=kind[-1];pair('calf'+s,'thigh'+s,smooth(.555,.655,y))
  ix=y<.19;J[ix,0]=joint['foot'+s];J[ix,1]=joint['calf'+s];a=smooth(.08,.17,y[ix]);W[ix,0]=1-a;W[ix,1]=a
 elif kind.startswith('hand'):pair(kind,kind,0)
 elif kind.startswith('coat'):pair('hips',kind,smooth(1.1,.65,y))
 else:raise ValueError(kind)
 assert np.isfinite(W).all()and np.allclose(W.sum(1),1)
 return J,W
def skin_attrs(pr, P, rig, name):
 J,W=weights(P,rig,name);pr['attributes']['JOINTS_0']=append(J,'VEC4',34962);pr['attributes']['WEIGHTS_0']=append(W,'VEC4',34962)
headring=None
for ni in headnodes:
 node=nodes[ni];pr=doc['meshes'][node['mesh']]['primitives'][0];P=read(pr['attributes']['POSITION'])
 P=(P*np.float32(.26)+np.array([0,1.70,0],dtype='f4')).astype('<f4')
 pr['attributes']['POSITION']=append(P,'VEC3',34962,True)
 skin_attrs(pr,P,'head',node['name']);node['skin']=0
 if node['name']=='head':
  # The generic film head has a diagnostic closed neck base. Remove only its coplanar cap
  # and preserve the exact remaining native triangles; bridge 72 true neck-rim vertices to body.
  idx=read(pr['indices']).reshape(-1,3).astype('<u4');bottom=np.abs(P[:,1]-P[:,1].min())<1e-6
  keep=~bottom[idx].all(1);capRemoved=int((~keep).sum());assert capRemoved==72
  idx=idx[keep];pr['indices']=append(idx,'SCALAR',34963)
  from collections import Counter
  unique,inv=np.unique(P,axis=0,return_inverse=True);ff=inv.ravel()[idx]
  edges=Counter(tuple(sorted((a,b)))for f in ff for a,b in zip(f,np.roll(f,-1)))
  ids=np.unique([i for e,n in edges.items()if n==1 for i in e]);headring=unique[ids]
  headring=headring[np.abs(headring[:,1]-P[:,1].min())<1e-6];assert len(headring)==72
  headring=headring[np.argsort(np.mod(np.arctan2(headring[:,0]-headring[:,0].mean(),headring[:,2]-headring[:,2].mean()),2*np.pi))]
# Preserve original film-head materials + textures; baked source pigment unlit so source illumination isn't applied twice.
for mat in doc['materials']:
 mat.setdefault('extensions',{})['KHR_materials_unlit']={}
doc['extensionsUsed']=list(dict.fromkeys(doc.get('extensionsUsed',[])+['KHR_materials_unlit']))
g=json.loads((O/'authored-body-hair.json').read_text());material={}
def lin(x):return x/12.92 if x<=.04045 else ((x+.055)/1.055)**2.4
for k,c in g['materials'].items():
 material[k]=len(doc['materials']);doc['materials'].append({'name':k,'pbrMetallicRoughness':{'baseColorFactor':[*(lin(x)for x in c),1],'metallicFactor':.15 if k=='Gold'else 0,'roughnessFactor':.60 if k=='Gold'else .86}})
def normals(P,F):
 f=P[F].astype(float);cr=np.cross(f[:,1]-f[:,0],f[:,2]-f[:,0]);N=np.zeros_like(P,dtype='f8')
 for i in range(3):np.add.at(N,F[:,i],cr)
 N/=np.maximum(np.linalg.norm(N,axis=1)[:,None],1e-30)
 return N.astype('<f4')
new=[]
for item in g['meshes']:
 name=item['name'];p=np.asarray(item['positions'],dtype='<f4').reshape(-1,3);f=np.asarray(item['indices'],dtype='<u4').reshape(-1,3);uv=np.asarray(item['uv'],dtype='<f4').reshape(-1,2);normal=np.asarray(item['normals'],dtype='<f4').reshape(-1,3)
 assert len(p)==len(normal)==len(uv)
 if name=='visible upper torso and neck seat':
  # Last 24 ring vertices are actual upper neck; remove top cap and attach exact head rim.
  assert len(p)==11*24+2
  ids=np.arange(len(p)-26,len(p)-2);assert len(ids)==24
  # Keep lower torso native positions; bridge exact head rim to lower body ring.
  # Choose angular phase by matching every third rim point to the 24-body ring.
  k=min(range(72),key=lambda k:np.linalg.norm(p[ids][:,[0,2]]-np.roll(headring,k,axis=0)[::3][:,[0,2]]))
  ring=np.roll(headring,k,axis=0)
  f=f[~np.any(f==len(p)-1,axis=1)];p=p[:-1];uv=uv[:-1]
  base=len(p);p=np.vstack([p,ring.astype('<f4')]);uv=np.vstack([uv,np.c_[np.arange(72)/72,np.ones(72)].astype('<f4')])
  conn=[]
  for j in range(24):
   a,b=int(ids[j]),int(ids[(j+1)%24]);hs=[base+((3*j+m)%72)for m in range(4)]
   conn.extend([[a,hs[0],hs[1]],[a,hs[1],hs[2]],[a,hs[2],hs[3]],[a,hs[3],b]])
  f=np.vstack([f,np.array(conn,dtype='<u4')[:,::-1]])
  normal=normals(p,f)
 prim={'attributes':{'POSITION':append(p,'VEC3',34962,True),'NORMAL':append(normal,'VEC3',34962),'TEXCOORD_0':append(uv,'VEC2',34962)},'indices':append(f.astype('<u4'),'SCALAR',34963),'material':material[item['material']]}
 skin_attrs(prim,p,item['rig'],name)
 ni=len(doc['nodes']);new.append(ni);mi=len(doc['meshes']);doc['meshes'].append({'name':name,'primitives':[prim]});doc['nodes'].append({'name':name,'mesh':mi,'skin':0,'extras':{'authored_part':name,'rig_region':item['rig']}})
# Actual native editable skeleton motion, modest standalone exploration; not a physics-approved animation.
def quat(axis,deg):
 v=np.asarray(axis,float);v/=np.linalg.norm(v);a=np.radians(deg)/2;return [*(v*np.sin(a)),float(np.cos(a))]
times=np.array([0,1,2,3,4],dtype='<f4');ti=append(times,'SCALAR',minimum=True);channels=[];samplers=[]
for name,axis,angle in [('head',[0,1,0],[0,8,0,-8,0]),('upperarmL',[0,0,1],[0,-3,0,3,0]),('upperarmR',[0,0,1],[0,3,0,-3,0]),('coatL',[0,0,1],[0,-2,0,2,0]),('coatR',[0,0,1],[0,2,0,-2,0])]:
 values=np.array([quat(axis,d)for d in angle],dtype='<f4');k=len(samplers);samplers.append({'input':ti,'output':append(values,'VEC4'),'interpolation':'LINEAR'});channels.append({'sampler':k,'target':{'node':baseJ+joint[name],'path':'rotation'}})
doc['animations']=[{'name':'Willow_idle_turn_demo','channels':channels,'samplers':samplers}]
doc['scenes']=[{'name':'Willow independent reconstruction','nodes':[baseJ]+headnodes+new}];doc['scene']=0
doc['asset']['generator']='Animake independent Willow reconstruction / film-head + authored stations + RMF leaves'
doc['buffers']=[{'byteLength':len(buf)}];txt=json.dumps(doc,separators=(',',':')).encode();txt+=b' '*((-len(txt))%4);buf.extend(b'\0'*((-len(buf))%4));out=O/'willow-rebuilt.glb'
out.write_bytes(struct.pack('<4sII',b'glTF',2,28+len(txt)+len(buf))+struct.pack('<I4s',len(txt),b'JSON')+txt+struct.pack('<I4s',len(buf),b'BIN\0')+buf)
receipt={'new_head_input_sha256':hashlib.sha256(raw).hexdigest(),'candidate_sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'nodes':len(doc['nodes']),'meshes':len(doc['meshes']),'skins':len(doc['skins']),'bones':len(bones),'animations':len(doc['animations']),'native_triangles':sum(doc['accessors'][p['indices']]['count']//3 for m in doc['meshes'] for p in m['primitives']),'hair_locks':len(g['guide_receipt']),'neck_edge_sample_count':len(headring),'scope':'Static film-painted optical patches and mouth pocket, actual connected ears, newly authored rest geometry and one native exploratory bone animation. Not facial articulation or physical motion acceptance.'}
(O/'assembly.json').write_text(json.dumps(receipt,indent=2)+'\n');print(receipt)
