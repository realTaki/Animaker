"""Actual original Akane body native size family. Dedicated source-known anchor vs target-M access."""
from pathlib import Path
import sys,hashlib,json,collections,numpy as np
from scipy.spatial.transform import Rotation
from PIL import Image
S=Path('${ANIMAKE_AUTHORIZED_SIROINO_SOURCE_ROOT}');R=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path[:0]=[str(S),str(R)]
from donor_probe import FBX,text,properties,polies,patch_assets
from base.qa.render_views import Camera,raster,clay
D=Path(__file__).resolve().parent;N=768
FAMILIES={'UpperArm':{'target':'UppreArm_M','axis':'x','stations':[.22,.26,.30],'center':[.26,1.115,0.],'span':.20},'LowerArm':{'target':'LowerArm_M','axis':'x','stations':[.37,.41,.45],'center':[.41,1.115,0.],'span':.20},'UpperLeg':{'target':'UpperLeg_M','axis':'y','stations':[.58,.63,.68],'center':[0.,.63,.02],'span':.40},'LowerLeg':{'target':'LowerLeg_M','axis':'y','stations':[.17,.24,.32],'center':[0.,float(np.mean([.17,.24,.32])),.02],'span':.40}}
HELD=((-35,0),(35,0),(0,35),(45,25),(-45,25))
sha=lambda b:hashlib.sha256(b).hexdigest()
def hf(p):return sha(Path(p).read_bytes())
def ah(a):return sha(np.ascontiguousarray(a).tobytes())
def wr(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def raw():
 A=patch_assets()[0]['PC_akane.fbx'];assert sha(A)=='6dc8bfd74835e482f625a6a27843d2780a898153fef5a0a51de060bfe476e926';return A
def load(A,target=False):
 f=FBX(A);objs={x.props[0]:x for x in f.tree('Objects').kids if x.props and isinstance(x.props[0],int)};inc=collections.defaultdict(list)
 for n in f.tree('Connections').kids:
  if n.name=='C'and len(n.props)>=3 and all(isinstance(x,int)for x in n.props[1:3]):inc[n.props[2]].append(n.props[1])
 def kids(i,k,s=None):return [objs[j]for j in inc[i]if j in objs and objs[j].name==k and(s is None or text(objs[j].props[2])==s)]
 m=next(x for x in objs.values()if x.name=='Model'and text(x.props[1])=='SiroinoSotai_PC');g=kids(m.props[0],'Geometry','Mesh')[0];p=properties(m);rot=Rotation.from_euler('xyz',p.get('Lcl Rotation',[0,0,0]),degrees=True);sc=np.array(p.get('Lcl Scaling',[1,1,1]));P=rot.apply(g.value('Vertices').reshape(-1,3)*sc)+np.array(p.get('Lcl Translation',[0,0,0]));F=polies(g.value('PolygonVertexIndex'));T=np.array([[q[0],q[j],q[j+1]]for q in F for j in range(1,len(q)-1)])
 uv=g.first('LayerElementUV');u=uv.value('UV').reshape(-1,2);ix=uv.value('UVIndex');u=u[ix if ix is not None else np.arange(sum(map(len,F)))];st=np.r_[0,np.cumsum([len(q)for q in F])[:-1]];UV=np.array([[u[o],u[o+j],u[o+j+1]]for q,o in zip(F,st)for j in range(1,len(q)-1)])
 nl=g.first('LayerElementNormal');N0=nl.value('Normals').reshape(-1,3);NI=nl.value('NormalsIndex');NI=NI if NI is not None else np.arange(sum(map(len,F)));assert text(nl.value('MappingInformationType'))=='ByPolygonVertex'and len(NI)==sum(map(len,F));N0=rot.apply(N0[NI]/sc);N0=np.array([[N0[o],N0[o+j],N0[o+j+1]]for q,o in zip(F,st)for j in range(1,len(q)-1)])
 known={k+'_'+p for k in FAMILIES for p in ('Slim','L')};hidden={x['target']for x in FAMILIES.values()};sh={};truth={};meta={};skin=[]
 for s in kids(g.props[0],'Deformer','Skin'):
  for cl in kids(s.props[0],'Deformer','Cluster'):
   ix=cl.value('Indexes');w=cl.value('Weights');bl=kids(cl.props[0],'Model')[0]
   if ix is not None and w is not None:skin.append({'cluster':text(cl.props[1]),'bone':text(bl.props[1]),'I':ah(ix),'W':ah(w),'bind':ah(cl.value('TransformLink')),'meshTransform':ah(cl.value('Transform'))})
 for b in kids(g.props[0],'Deformer','BlendShape'):
  for c in kids(b.props[0],'Deformer','BlendShapeChannel'):
   k=text(c.props[1])
   if k not in known|hidden:continue
   ss=kids(c.props[0],'Geometry','Shape');assert len(ss)==1;z=ss[0];ix=z.value('Indexes');w=np.asarray(c.value('FullWeights'));assert ix is not None and len(ix)==len(np.unique(ix))and np.all(w==100)
   meta[k]={'nativeSparseIndicesSHA':ah(ix),'nativeSparseRows':len(ix),'nativeSourceFullWeight100':True}
   if k in known or target:
    d=np.zeros_like(P);d[ix]=rot.apply(z.value('Vertices').reshape(-1,3)*sc);assert np.isfinite(d).all()
    if k in known:sh[k]=d
    else:truth[k]=d
 assert len(P)==8435 and len(T)==16732 and set(sh)==known and set(meta)==known|hidden and bool(truth)==target
 return {'P':P,'F':F,'T':T,'UV':UV,'N':N0,'sourceSkin':skin,'sourceMetadata':meta,'known':sh,'truth':truth}
def attrs(g):return {k:ah(g[k])for k in ('P','T','UV','N')}|{'nativeSkin':g['sourceSkin'],'nativeKeyMeta':g['sourceMetadata']}
def cam(family,ang):
 q=FAMILIES[family];return Camera(q['center'],q['span'],ang[0],ang[1],(N,N))
def train_angles(family):return ((0,0),(0,90))if FAMILIES[family]['axis']=='x'else ((0,0),(90,0))
def mask(g,P,family,a):
 c=cam(family,a);h,_,_=raster(c(P),g['T'],c.size,one_sided=False);return h>=0
def measure(family,masks):
 f=FAMILIES[family];widths=[];ids=[]
 for a,m in zip(train_angles(family),masks):
  assert m.shape==(N,N);c=cam(family,a);s=np.asarray(f['stations']);center=f['center']
  if f['axis']=='x':
   pos=np.c_[s,np.full(len(s),center[1]),np.zeros(len(s))];ks=np.clip(np.rint(c(pos)[:,0]-.5).astype(int),0,N-1)
   for k in ks:
    v=np.flatnonzero(m[:,k]);assert len(v) and v.min()>0 and v.max()<N-1;widths.append(int(v.max()-v.min()+1)*f['span']/N*1000)
  else:
   pos=np.c_[np.zeros(len(s)),s,np.zeros(len(s))];ks=np.clip(np.rint(c(pos)[:,1]-.5).astype(int),0,N-1)
   for k in ks:
    mm=m[k].copy()
    if a[0]==0:mm[:N//2]=False
    v=np.flatnonzero(mm);assert len(v) and v.max()<N-1 and (a[0]==0 or v.min()>0);widths.append(int(v.max()-v.min()+1)*f['span']/N*1000)
  ids+=list(map(int,ks))
 return {'stationPixelIndices':ids,'actualSixWidthsMM':widths,'scalarMeanMM':float(np.mean(widths))}
def source_native_read(g,P,family,a):
 c=cam(family,a);h,b,d=raster(c(P),g['T'],c.size,one_sided=False);ok=h>=0;im=clay(P,g['T'],h,c);return im,ok,d
