import numpy as np, scipy.sparse as sp,json,hashlib,sys
from scipy.spatial import cKDTree
from PIL import Image
from scipy.ndimage import binary_fill_holes,label
from pathlib import Path
import importlib.util
spec=importlib.util.spec_from_file_location('glb','pilot-glb.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);A=mod.Asset('study/baseline.glb')
fit=np.load('study/fair-input.npz');P=fit['P']; I=fit['I']; low=fit['low']; S=sp.load_npz('study/cc1-linear.npz');c=json.load(open('tasks/pilot/profile/pilot-neutral-quads.json'));cfg=json.load(open('tasks/pilot/profile/pilot-malar-rest.json'))
world,I=A.world_mesh('Face');assert np.array_equal(I,fit['I'])
i,n=A.nodes['Face'];attrs=A.J['meshes'][n['mesh']]['primitives'][0]['attributes'];sk=A.J['skins'][n['skin']];mat=np.array([A.world[k] for k in sk['joints']])@A.arr(sk['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1)
idx=A.arr(attrs['JOINTS_0']).astype(int);w=A.arr(attrs['WEIGHTS_0']).astype(float);transform=np.einsum('vjik,vj->vik',mat[idx],w)[:,:3,:3]; assert np.max(np.abs(np.einsum('vij,vj->vi',transform,P)+np.einsum('vji,vj->vi',mat[idx,:,:][:,:,:3,3],w)-world))<1e-9
# Strong protection: any complete existing head triangle whose world AABB comes within 7.5 mm of any fixed eye/brow/nose mesh bbox.
fixed=set(np.asarray(fit['highfixed']).nonzero()[0].tolist());p=world[I]
for name in A.nodes:
 if name=='Face' or name in ('Hair','Temporal_roots','Torso','Legs','Coat','Pistol'):continue
 q,_=A.world_mesh(name);lo=q.min(0)-.0075;hi=q.max(0)+.0075;near=((p.max(1)>=lo)&(p.min(1)<=hi)).all(1)
 fixed.update(I[near].ravel().tolist())
# Pin actual head supports close to the body upper-neck surface. Use actual world triangle boxes within 6.5mm of head high vertices (distance to closest vertex is conservative for contact when coupled with exact contact gate).
body,bi=A.world_mesh('Torso');bv=body[body[:,1]>world[:,1].min()-.018]
d=cKDTree(bv).query(world)[0];near=d<.0075
fixed.update(I[(near[I]).any(1)].ravel().tolist())
# Preserve all original loops, original reviewed jaw/neck attachment IDs, and CC1 supports of actual fixed high triangles.
pins=set(S[np.asarray(sorted(fixed))].nonzero()[1]);pins.update(np.asarray(cfg['neckAttachmentPins']).tolist())
for rings in c['loops'].values():
 for ids in rings:pins.update(ids)
guard=np.ones(len(low));guard[list(pins)]=0
# one graph taper beyond fixed support, to maintain a wide carrier interface.
edges=set()
for f in c['faces']:
 for a,b in zip(f,np.roll(f,-1)):edges.add(tuple(sorted((a,b))))
edge=np.array(sorted(edges));adj=sp.coo_matrix((np.ones(len(edge)*2),(np.r_[edge[:,0],edge[:,1]],np.r_[edge[:,1],edge[:,0]])),shape=(len(low),len(low))).tocsr()
pinned=np.zeros(len(low));pinned[list(pins)]=1
neighbor=(adj@pinned)>0
guard[(guard>0)&neighbor]=.35
# physical low controls normalized to observed assembly. One independent signed semantic field per control.
x,y,z=low.T*1000; ax=abs(x)
def s(a,b,v):
 t=np.clip((v-a)/(b-a),0,1);return t*t*(3-2*t)
def band(a,b,c,d,v):return s(a,b,v)*(1-s(c,d,v))
basis=[];names=[]
def add(name,axis,weights,sign=None):
 v=np.zeros((len(low),3));v[:,axis]=weights*guard/1000*(1 if sign is None else sign);basis.append(v);names.append(name)
# anterior jaw/inferior chin control, lateral mandible and posterior nape.
add('chin_depth',2,band(1443,1452,1471,1486,y)*s(18,48,z)*(1-s(28,55,ax)))
add('chin_height',1,band(1443,1452,1471,1486,y)*s(18,48,z)*(1-s(28,55,ax)))
add('jaw_side_height',1,band(1445,1463,1487,1507,y)*band(3,20,58,80,z)*s(14,44,ax))
add('jaw_side_depth',2,band(1447,1463,1491,1510,y)*band(3,22,58,80,z)*s(10,42,ax))
add('jaw_side_width',0,band(1447,1463,1491,1510,y)*band(3,22,58,80,z)*s(10,42,ax),np.sign(x))
add('nape_depth',2,band(1457,1474,1511,1536,y)*(1-s(-32,-6,z))*(1-s(45,69,ax)))
add('nape_height',1,band(1457,1474,1511,1536,y)*(1-s(-32,-6,z))*(1-s(45,69,ax)))
add('submandibular_depth',2,band(1443,1459,1490,1509,y)*band(-32,-11,20,50,z)*(1-s(35,63,ax)))
Alo=np.stack(basis,axis=2);Bhi=np.stack([S@Alo[:,:,k] for k in range(len(names))],axis=2);Bworld=np.einsum('vij,vjk->vik',transform,Bhi)
print('controls:',[(name,int((abs(Alo[:,:,k]).max(1)>1e-12).sum()),float(abs(Bworld[:,:,k]).max()*1000))for k,name in enumerate(names)])
print('pins',len(pins),'fixed high',len(fixed),'total movable high',int(np.any(abs(Bhi)>1e-12,axis=(1,2)).sum()))
# real source raw mask and camera transform. Derive one shared physical source depth origin
# from upper skull row support in ±90 prior registered views, not fit lower jaw.
data=json.load(open('study/baseline-source-contour.json'));s0=data['scale'];dx,dy=data['translation'];cams=json.load(open('study/cameras.json'));actual=json.load(open('study/baseline-actual.json'));im=np.array(Image.open('study/baseline-actual.png').convert('RGB'));W,H=480,520
def swarp(i,shift):
 f=cams[i]['bare'];im=Image.open(f'study/source-frame-{f:03}.png').convert('RGB')
 a=np.asarray(im.transform((W,H),Image.Transform.AFFINE,(1/s0,0,-(dx+shift)/s0,0,1/s0,-dy/s0),resample=Image.Resampling.BILINEAR,fillcolor=(192,194,196)))
 r,g,b=a.astype(int).transpose(2,0,1); raw=(r-b>14)&(r>115)&(g>75)&(b>55)
 labs,n=label(raw);ct=np.bincount(labs.ravel());ct[0]=0
 return a,binary_fill_holes(labs==ct.argmax())
def model(i):
 v=im[2600:3120,i*480:(i+1)*480]
 return v,(v[:,:,0]>128)&(v[:,:,2]<80)
def endpoint(m,y,k):
 z=np.flatnonzero(m[y]);return z[[0,-1][k]] if len(z)>20 else None
regs=[]
for i in (2,4):
 m=model(i)[1];s=swarp(i,0)[1];sg=-np.sin(np.deg2rad(cams[i]['yaw']))
 for y in range(95,265,2):
  for k in (0,1):regs.append((endpoint(m,y,k)-endpoint(s,y,k))*sg)
shift=float(np.median(regs));print('GLOBAL SOURCE DEPTH X AT +FRONT',shift)
# source frame registration fixed, evaluate both head-triangle support and external pixel source.
rec=[];screens=[];Bscreens=[];projection=[]
for i,camera in enumerate(cams):
 u=actual['cameras'][camera['id']];K=np.array(u['projection']).reshape(4,4).T@np.linalg.inv(np.array(u['world']).reshape(4,4).T)
 q=(np.c_[world,np.ones(len(world))]@K.T)[:,:2];scr=q*np.array([W/2,-H/2])+[W/2,H/2];D=np.einsum('ij,vjk->vik',K[:2,:3],Bworld)*np.array([W/2,-H/2])[None,:,None]
 screens.append(scr);Bscreens.append(D);projection.append(K)
 src=swarp(i, -shift*np.sin(np.deg2rad(camera['yaw'])))[1];v,m=model(i)
 # at fit profiles: lower anterior contour from below nose toward actual chin, posterior lower skull from lower temple toward attachment.
 # at other cameras: comparable lower jaw bands for same-clip regression, exclude model endpoint touching true neck/body.
 for y in range(310,427,3):
  for k in (0,1):
   front=((i==2 and k==1)or(i==4 and k==0));profile=i in (2,4)
   if profile and not ((front and 353<=y<=425)or(not front and 310<=y<=369)):continue
   q0=endpoint(m,y,k);p0=endpoint(src,y,k)
   if q0 is None or p0 is None:continue
   test=v[y,np.clip(q0+(-2 if k==0 else 2),0,W-1)]
   # actual adjacent background: exclude red internal boundary lying against other physical parts.
   if np.max(test)>25:continue
   rec.append(dict(cam=i,side=k,row=y,source=int(p0),oldPixel=int(q0),fit=profile))
print('fit/reg',sum(x['fit'] for x in rec),sum(not x['fit'] for x in rec))
Path('study/jaw-observations.json').write_text(json.dumps(dict(singleSourceDepthRegistrationPx=shift,registrationScope='upper skull y95..264, both side views, mirrored by sin(yaw), all lower views use same shift',observations=rec,names=names,pins=len(pins),fixedHigh=len(fixed)),indent=2))
np.savez('study/jaw-input.npz',low=low,P=P,I=I,world=world,Alo=Alo,Bworld=Bworld,screens=screens,Bscreens=Bscreens,projection=projection)
