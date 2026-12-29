from inspect_fbx import *
import tarfile
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
def raw_zip(zipname,filename):
 with zipfile.ZipFile(D/'private'/zipname)as z:return z.read(next(p for p in z.namelist()if p.endswith('/'+filename)))
def patch_assets():
 with zipfile.ZipFile(D/'private'/'Akane_1.1_patch.zip') as z,z.open(z.namelist()[0])as f,tarfile.open(fileobj=f,mode='r|gz')as t:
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
def union_map(n,pairs):
 p=np.arange(n)
 def find(a):
  while a!=p[a]:p[a]=p[p[a]];a=p[a]
  return a
 for a,b in pairs:
  a,b=find(a),find(b)
  if a!=b:p[b]=a
 return np.array([find(i)for i in range(n)])
def components(P,F,weld=False):
 W=union_map(len(P),cKDTree(P).query_pairs(1e-7,output_type='ndarray'))if weld else np.arange(len(P))
 UF=[W[q]for q in F]
 es=collections.defaultdict(list)
 for i,f in enumerate(UF):
  for a,b in zip(f,np.roll(f,-1)):
   es[tuple(sorted((a,b)))].append((i,a,b))
 C=union_map(len(P),list(es))
 V=W[C[W]] # root vertex representative
 compid=np.array([V[q[0]]for q in F])
 counts=collections.Counter(compid.tolist());result=[]
 for k,ct in counts.most_common():
  fi=np.flatnonzero(compid==k);vs=np.unique(np.concatenate([F[i]for i in fi]));Q=P[vs]
  tri=sum(len(F[i])-2 for i in fi);edges={e:d for e,d in es.items()if V[e[0]]==k}
  bd=[e for e,d in edges.items()if len(d)==1]
  if bd:
   vb=np.unique(np.ravel(bd));bl=union_map(len(P),bd);loops=[]
   for j in np.unique(bl[vb]):
    vv=vb[bl[vb]==j];pts=P[vv];counts0=collections.Counter(np.ravel([e for e in bd if bl[e[0]]==j]));loops.append((len(vv),max(counts0.values())==2 and min(counts0.values())==2,np.round(pts.mean(0),5).tolist(),np.round(np.ptp(pts,axis=0),5).tolist()))
  else:loops=[]
  result.append(dict(root=int(k),tri=tri,rawV=len(vs),uniqueV=len(np.unique(W[vs])),bounds=np.round([Q.min(0),Q.max(0)],5).tolist(),mid=np.round(Q.mean(0),5).tolist(),polys=len(fi),rawFaceIndices=fi,rawVIndices=vs,boundaryEdges=len(bd),loops=loops,nonman=sum(len(v)>2 for v in edges.values()),sameDir=sum(len(v)==2 and v[0][1:]==v[1][1:]for v in edges.values())))
 return result
if __name__=='__main__':
 patch,_=patch_assets()
 for name,raw in [('Akane',patch['PC_akane.fbx']),('Sick',raw_zip('Sick_v1.1.zip','Sick.fbx'))]:
  d=mesh_data(raw);g=d['Body']
  print(name,'world head',g['P'].min(0),g['P'].max(0),flush=True)
  for weld in (False,True):
   cc=components(g['P'],g['F'],weld)
   print('WELD',weld,len(cc),'total',sum(c['tri']for c in cc),flush=True)
   for i,c in enumerate(cc[:45]):
    print(i,c['tri'],c['rawV'],c['uniqueV'],c['boundaryEdges'],'nonman',c['nonman'],'sameDir',c['sameDir'],'loc',c['mid'],'extent',np.round(np.array(c['bounds'])[1]-np.array(c['bounds'])[0],4).tolist(),'loops',c['loops'][:8],flush=True)
