"""Bounded private read-only SiroinoSotai native FBX extraction from the authorized CC0 zip."""
import os,sys,hashlib,zipfile,json,collections
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,os.environ['ANIMAKE_FBX_HELPERS'])
from inspect_fbx import FBX,text,properties,polies
D=Path(__file__).resolve().parent
ZIP=D/'private/SiroinoSotai_1.0.zip'
sha=lambda b:hashlib.sha256(b).hexdigest()
EXPECTED={'PC':'73aa62ee0a8805cda3a1649ffffb4a4899412f4da60bd206787602c7c19af0b0','Mobile':'7102dcfdbfa631d17cab3aa84fcb650f3d890cf3b04cdc2bd5b1a1177ee7c811'}
def extract(which):
 z=zipfile.ZipFile(ZIP);data=z.read(f'SiroinoSotai_1.0/SiroinoSotai_{which}.fbx');assert sha(data)==EXPECTED[which]
 file=FBX(data);obs={int(x.props[0]):x for x in file.tree('Objects').kids if x.props and isinstance(x.props[0],int)}
 kind=lambda i,k:obs[i].name==k
 sig=lambda i:text(obs[i].props[2]) if len(obs[i].props)>2 else ''
 name=lambda i:text(obs[i].props[1])
 parents=collections.defaultdict(list);children=collections.defaultdict(list)
 for x in file.tree('Connections').kids:
  if x.name!='C' or len(x.props)<3:continue
  t,a,b=text(x.props[0]),x.props[1],x.props[2]
  if isinstance(a,int)and isinstance(b,int):parents[a].append(b);children[b].append(a)
 geom=next(i for i in obs if kind(i,'Geometry')and sig(i)=='Mesh');g=obs[geom]
 P=g.value('Vertices').reshape(-1,3).copy();F=np.asarray(polies(g.value('PolygonVertexIndex')),int);assert F.shape==(16704 if which=='PC' else 3500,3)
 U=[];un=[]
 for l in (x for x in g.kids if x.name=='LayerElementUV'):
  assert text(l.value('MappingInformationType'))=='ByPolygonVertex' and text(l.value('ReferenceInformationType'))=='IndexToDirect'
  uv=l.value('UV').reshape(-1,2);idx=l.value('UVIndex');assert len(idx)==F.size
  U.append(uv[idx].reshape(-1,3,2));un.append(text(l.value('Name')))
 N0=g.first('LayerElementNormal');assert text(N0.value('MappingInformationType'))=='ByPolygonVertex' and text(N0.value('ReferenceInformationType'))=='IndexToDirect'
 NN=N0.value('Normals').reshape(-1,3)[N0.value('NormalsIndex')].reshape(-1,3,3)
 skin=next(i for i in children[geom]if i in obs and kind(i,'Deformer')and sig(i)=='Skin')
 clusters=[i for i in children[skin]if i in obs and kind(i,'Deformer')and sig(i)=='Cluster'];assert len(clusters)==60
 joints=[];bind=[];transform=[];w=np.zeros((len(P),len(clusters)))
 for j,c in enumerate(clusters):
  x=obs[c];bn=next(i for i in children[c]if i in obs and kind(i,'Model'));joints.append(bn)
  w[x.value('Indexes'),j]=x.value('Weights')
  bind.append(x.value('TransformLink').reshape(4,4).T)
  transform.append(x.value('Transform').reshape(4,4).T)
 bind=np.asarray(bind);transform=np.asarray(transform)
 # Source cluster's inverse-link-to-exact-mesh map; product should be consistent.
 bm=bind@transform;assert np.linalg.norm(bm-bm[0],axis=(-2,-1)).max()<2e-6
 X=bm[0];R=Rotation.from_euler('x',-90,degrees=True).as_matrix()
 assert np.max(np.abs(X[:3,:3]-R))<1e-6 and np.linalg.norm(X[:3,3])<1e-6
 P=P@R.T;NN=NN@R.T
 parent=[]
 for j in joints:
  u=next((i for i in parents[j]if i in joints),None);parent.append(joints.index(u)if u is not None else -1)
 names=[name(i)for i in joints];assert len(set(names))==60
 # Native blendshape sparse offsets (Blender FBX exporter relative deltas).
 shapes=[];shapeN=[];shape_names=[]
 b=next(i for i in children[geom]if kind(i,'Deformer') and sig(i)=='BlendShape')
 for c in children[b]:
  if not kind(c,'Deformer')or sig(c)!='BlendShapeChannel':continue
  s=next(i for i in children[c]if kind(i,'Geometry')and sig(i)=='Shape');shape=obs[s]
  v=shape.value('Indexes');d=shape.value('Vertices').reshape(-1,3);dn=shape.value('Normals').reshape(-1,3);assert len(v)==len(d)==len(dn)
  pdisc=np.zeros_like(P);ndisc=np.zeros_like(P);pdisc[v]=d@R.T;ndisc[v]=dn@R.T
  shapes.append(pdisc);shapeN.append(ndisc);shape_names.append(name(c))
 assert len(shapes)==98
 # Source physical frame P and all four UVs per original polygon corner.
 U=np.stack(U,-2);return {'P':P,'F':F,'N':NN,'UV':U,'W':w,'bind':bind,'parent':np.asarray(parent),'joints':names,'morphP':np.asarray(shapes),'morphN':np.asarray(shapeN),'morph_names':shape_names,'uv_names':un,'mesh_bind_consistency_max':float(np.linalg.norm(bm-bm[0],axis=(-2,-1)).max()),'source_sha':EXPECTED[which],'source_material':properties(next(x for x in obs.values()if x.name=='Material'))}
def export_private_npz():
 for k in EXPECTED:
  a=extract(k);P=a['P'];F=a['F'];W=a['W'];names=a['joints'];B=a['bind']
  d=np.sum(W>1e-10,axis=1)
  print(k,'T',len(F),'V',len(P),'UV',a['UV'].shape,a['uv_names'],'W sums',W.sum(1).min(),W.sum(1).max(),'max weights',d.max(),'morph',len(a['morph_names']),'morph normal nonzero',np.any(a['morphN']!=0),'bind residual',a['mesh_bind_consistency_max'])
  for n in ['Hips','Chest','Neck','LowerArm_L','UpperArm_L','Hand_L','LowerLeg_L','Foot_L','Toe_L','IndexIntermediate_L','IndexDistal_L']:
   i=names.index(n);print(n,np.round(B[i][:3,3],5),int((W[:,i]>.001).sum()))
  print('bounds',P.min(0),P.max(0))
  np.savez_compressed(D/f'{k}-source-private.npz',P=P,F=F,N=a['N'],UV=a['UV'],W=W,bind=B,parent=a['parent'],joints=names,morphP=a['morphP'],morphN=a['morphN'],morph_names=a['morph_names'],uv_names=a['uv_names'])
  meta={k:v for k,v in a.items()if k in ('joints','morph_names','uv_names','mesh_bind_consistency_max','source_sha','source_material')}
  (D/f'{k}-source-receipt.json').write_text(json.dumps(meta,indent=2)+'\n')
if __name__=='__main__':export_private_npz()
