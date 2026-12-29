from inspect_fbx import *
import tarfile
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
def raw_zip(zipname,filename):
 with zipfile.ZipFile(D/'private'/zipname)as z:return z.read(next(p for p in z.namelist()if p.endswith('/'+filename)))
def patch_assets():
 with zipfile.ZipFile(Path(os.environ['ANIMAKE_AKANE_PATCH']).resolve(strict=True)) as z,z.open(z.namelist()[0])as f,tarfile.open(fileobj=f,mode='r|gz')as t:
  paths={};assets={}
  for m in t:
   if not m.isfile():continue
   k,_,ext=m.name.partition('/')
   if ext=='pathname' and m.size<8192:paths[k]=t.extractfile(m).read().decode('utf-8','replace')
   if ext=='asset' and m.size<20*2**20:
    r=t.extractfile(m).read()
    if r.startswith(b'Kaydara FBX Binary'):assets[k]=r
  return {Path(paths[k]).name:raw for k,raw in assets.items() if k in paths},list(paths.values())
def mesh_data(raw):
 f=FBX(raw);objs={x.props[0]:x for x in f.tree('Objects').kids if x.props and isinstance(x.props[0],int)}
 inc=collections.defaultdict(list);out=collections.defaultdict(list)
 for n in f.tree('Connections').kids:
  if n.name=='C'and len(n.props)>=3 and all(isinstance(x,int)for x in n.props[1:3]):
   a,b=n.props[1:3];inc[b].append(a);out[a].append(b)
 def children(k,typ,sub=None):
  return [objs[i]for i in inc[k]if i in objs and objs[i].name==typ and(sub is None or text(objs[i].props[2])==sub)]
 result={}
 for i,g in objs.items():
  if g.name!='Geometry' or text(g.props[2])!='Mesh':continue
  m=[objs[k] for k in out[i]if k in objs and objs[k].name=='Model'][0];name=text(m.props[1]);p=properties(m)
  assert not any(k in p for k in ('GeometricTranslation','GeometricRotation','GeometricScaling','PreRotation','PostRotation'))
  R=Rotation.from_euler('xyz',p.get('Lcl Rotation',[0,0,0]),degrees=True);S=np.array(p.get('Lcl Scaling',[1,1,1]));translation=np.array(p.get('Lcl Translation',[0,0,0]))
  W=R.apply(g.value('Vertices').reshape(-1,3)*S)+translation
  F=polies(g.value('PolygonVertexIndex'))
  T=np.array([[q[0],q[j],q[j+1]]for q in F for j in range(1,len(q)-1)])
  M=g.first('LayerElementMaterial').value('Materials')
  mats=[text(x.props[1]) for x in children(m.props[0],'Material')]
  if len(M)==1:M=np.repeat(M,len(F))
  assert len(M)==len(F)
  TM=np.repeat(M,[len(q)-2 for q in F])
  uv=g.first('LayerElementUV'); U=uv.value('UV').reshape(-1,2);UI=uv.value('UVIndex')
  if UI is None:UI=np.arange(sum(map(len,F)))
  U=U[UI].reshape(-1,2)
  starts=np.r_[0,np.cumsum([len(q)for q in F])[:-1]]
  TU=np.array([[U[o],U[o+j],U[o+j+1]]for q,o in zip(F,starts)for j in range(1,len(q)-1)])
  nl=g.first('LayerElementNormal');N=nl.value('Normals').reshape(-1,3);NI=nl.value('NormalsIndex')
  if NI is None:NI=np.arange(sum(map(len,F)))
  TN=None
  if text(nl.value('MappingInformationType'))=='ByPolygonVertex' and len(NI)==sum(map(len,F)):
   N=R.apply(N[NI]/S);TN=np.array([[N[o],N[o+j],N[o+j+1]]for q,o in zip(F,starts)for j in range(1,len(q)-1)])
  if name=='Body':assert TN is not None
  shapes={}
  for b in children(i,'Deformer','BlendShape'):
   for c in children(b.props[0],'Deformer','BlendShapeChannel'):
    for s in children(c.props[0],'Geometry','Shape'):
     ix=s.value('Indexes');v=s.value('Vertices')
     if ix is None or v is None:continue
     arr=np.zeros_like(W);arr[ix]=R.apply(v.reshape(-1,3)*S);shapes[text(c.props[1])]=arr
  sk=[]
  for si in children(i,'Deformer','Skin'):
   for c in children(si.props[0],'Deformer','Cluster'):
    ix=c.value('Indexes');w=c.value('Weights'); n=text(c.props[1])
    if ix is None or w is None:continue
    sk.append((n,ix,w))
  result[name]=dict(P=W,T=T,F=F,TM=TM,TU=TU,TN=TN,mat=mats,shapes=shapes,skin=sk)
 return result
