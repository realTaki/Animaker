"""Append only new actual rear/neck/ear parts to exact owned native e94ab2aa
GLB. Preserve original face P/I/UV, optical textures/materials and all normal
rows except the actual 56 shared outer seam (reconcile true geometric normal).
No new texture from source images, no hidden caps or render-conditioned parts.
"""
from pathlib import Path
import hashlib,struct,json,io,collections,os
import numpy as np
D=Path(__file__).resolve().parent;O=Path(os.environ.get('ANIMA_COMPLETE_DIR',str(D)));repair=bool(os.environ.get('ANIMA_CRANIAL_REPAIR'));N=D.parent
raw=(N/'native-face.glb').read_bytes();assert hashlib.sha256(raw).hexdigest()=='e94ab2aad689e4e4ae63796dcac0ce2d1844ec66a5b4e053e40eda9fb33601dc'
jl,_=struct.unpack_from('<II',raw,12);g=json.loads(raw[20:20+jl]);bl,_=struct.unpack_from('<II',raw,20+jl);buf=bytearray(raw[28+jl:28+jl+bl])
d=np.load(O/'complete.npz');P=d['P'].astype('float32');F=[d[k].astype('uint32')for k in ('S','C','E0','E1','R','K','A','B')]
def norms(p,i):
 t=p[i].astype(float);v=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);n=np.zeros_like(p,dtype=float)
 for j in range(3):np.add.at(n,i[:,j],v)
 q=np.linalg.norm(n,axis=1);n[q>1e-12]/=q[q>1e-12,None];n[q<=1e-12]=[0,1,0];return n.astype('float32')
Ns=norms(P,np.vstack(F))
def read(i):
 a=g['accessors'][i];v=g['bufferViews'][a['bufferView']];dt=np.dtype({5126:'<f4',5123:'<u2',5125:'<u4'}[a['componentType']]);n={'SCALAR':1,'VEC2':2,'VEC3':3}[a['type']];off=v.get('byteOffset',0)+a.get('byteOffset',0);return np.ndarray((a['count'],n),dtype=dt,buffer=buf,offset=off,strides=(v.get('byteStride',n*dt.itemsize),dt.itemsize))
# Preserve original actual front index/UV/texture data exactly; optional
# source-visible repair can change only upper cranium Z and true normals.
old=np.load(N/'aperture.npz')['P'].astype('float32')
front=np.unique(np.vstack(F[:4]));rear=np.unique(F[4]);seam=np.intersect1d(front,rear);assert len(seam)==56
movedIDs=np.flatnonzero(np.any(old!=P[:len(old)],axis=1))
assert not len(movedIDs) or (repair and np.array_equal(old[:,:2],P[:len(old),:2]) and (old[movedIDs,1]>.43).all())
affected=np.unique(np.concatenate([seam,*[f[np.isin(f,movedIDs).any(1)].ravel()for f in F[:4]]]))
changes=[];posChanges=[];maxChange=0.
for j,n in enumerate(g['nodes']):
 pr=g['meshes'][n['mesh']]['primitives'][0];xyz=read(pr['attributes']['POSITION']).copy();ii=read(pr['indices']).reshape(-1,3);ids=np.unique(F[j])
 assert np.array_equal(xyz,old[ids]) and np.array_equal(xyz[ii],old[F[j]])
 pos=read(pr['attributes']['POSITION']);cnt=int(np.count_nonzero(np.any(xyz!=P[ids],axis=1)));posChanges.append(cnt)
 if cnt:
  pos[:]=P[ids];a=g['accessors'][pr['attributes']['POSITION']];a['min']=pos.min(0).tolist();a['max']=pos.max(0).tolist()
 del pos
 ni=pr['attributes']['NORMAL'];geoN=read(ni);oldN=geoN.copy();mask=np.isin(ids,affected)
 geoN[mask]=Ns[ids[mask]];changes.append(int(np.count_nonzero(np.any(oldN!=geoN,axis=1))))
 a=g['accessors'][ni];a['min']=geoN.min(0).tolist();a['max']=geoN.max(0).tolist()
 if mask.any():
  delta=np.degrees(np.arccos(np.clip((oldN[mask].astype(float)*geoN[mask]).sum(1),-1,1)));maxChange=max(maxChange,float(delta.max()))
 del geoN
# Material base matches original fixed source skin texture background exactly
# in linear glTF factors, not copy facial UVs around head.
def lin(s):
 s=np.asarray(s,float)/255;return np.where(s<=.04045,s/12.92,((s+.055)/1.055)**2.4)
g['materials'].append({'name':'continuous intrinsic rear/neck skin','pbrMetallicRoughness':{'baseColorFactor':[*lin([250,217,201]).tolist(),1.0],'metallicFactor':0,'roughnessFactor':1}})
g['materials'].append({'name':'continuous intrinsic ear skin with fixed concha pigment','pbrMetallicRoughness':{'baseColorFactor':[1,1,1,1],'metallicFactor':0,'roughnessFactor':1}})
def put(x,typ,ct,target):
 offset=len(buf);buf.extend(x.tobytes());g['bufferViews'].append({'buffer':0,'byteOffset':offset,'byteLength':x.nbytes,'target':target});n={'SCALAR':1,'VEC2':2,'VEC3':3}[typ];q=x.reshape(-1,n);g['accessors'].append({'bufferView':len(g['bufferViews'])-1,'componentType':ct,'count':len(q),'type':typ,'min':q.min(0).tolist(),'max':q.max(0).tolist()});buf.extend(b'\0'*((-len(buf))%4));return len(g['accessors'])-1
for j,(name,i) in enumerate(zip(['native_rear_cranium','native_connected_neck','native_R_integrated_ear','native_L_integrated_ear'],F[4:])):
 ids=np.unique(i);m=np.full(len(P),-1,int);m[ids]=np.arange(len(ids));p=P[ids];n=Ns[ids];ii=m[i].astype('uint32')
 A={'POSITION':put(p,'VEC3',5126,34962),'NORMAL':put(n,'VEC3',5126,34962)}
 if j>=2:
  y,z=p[:,1],p[:,2];v=(y-.323)/.134;u=(z+.047-.016*v)/.081;r=np.sqrt(u*u+v*v)
  # Fixed intrinsic warmth focused within the physical concha; rim remains
  # exact same skin background, no baked shadow or source image.
  t=np.clip((1-r)/.45,0,1);t=t*t*t*(10+t*(-15+6*t));w=.65*t*np.exp(-((u-.13)/.60)**2-((v+.06)/.73)**2)
  rgb=np.asarray([250,217,201])[None,:]*(1-w[:,None])+np.asarray([221,148,142])[None,:]*w[:,None];A['COLOR_0']=put(lin(rgb).astype('float32'),'VEC3',5126,34962)
 pr={'attributes':A,'indices':put(ii,'SCALAR',5125,34963),'mode':4,'material':2 if j<2 else 3}
 g['meshes'].append({'name':name,'primitives':[pr]});g['nodes'].append({'name':name,'mesh':len(g['meshes'])-1});g['scenes'][g['scene']]['nodes'].append(len(g['nodes'])-1)
g['buffers'][0]['byteLength']=len(buf);g['asset']['generator']='Animake original native Manju complete static head, exact anterior geometry/pigment preserved; H-normalized diagnostic units'
j=json.dumps(g,separators=(',',':')).encode();j+=b' '*((-len(j))%4);o=O/'native-complete-head.glb';o.write_bytes(struct.pack('<4sII',b'glTF',2,12+8+len(j)+8+len(buf))+struct.pack('<II',len(j),0x4e4f534a)+j+struct.pack('<II',len(buf),0x004e4942)+buf)
r={'scope':('Original face <=.43H exactly retained, upper cranium Z-only and geometrically affected normal rows updated; all native original indices/UV/texture/material bytes preserved, original rear/neck/ear physical completion.' if repair else 'Original standard native front GLB preserved all original geometry/index/UV payloads and fixed texture/material; only actual shared outer seam 56 normal rows changed; append original real new physical rear/neck/ears.'),'sourceNativeSha256':hashlib.sha256(raw).hexdigest(),'actualCompleteSha256':hashlib.sha256(o.read_bytes()).hexdigest(),'originalFrontPositionRowsChangedByPrimitive':posChanges,'originalFrontNormalRowsChangedByPrimitive':changes,'trueSharedFrontSeamNodes':len(seam),'maxStoredNormalChangeDeg':maxChange,'newActualPrimitiveTriangles':[len(f)for f in F[4:]],'totalTriangles':sum(len(f)for f in F),'originalFrontTriangles':[len(f)for f in F[:4]],'cranialRepair':repair}
(O/'pack-receipt.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
