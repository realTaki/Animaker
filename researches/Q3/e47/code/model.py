"""Native source-neutral retained ahoge ring topology and two one-parameter edit families; no target shape extraction."""
from pathlib import Path
import sys,zipfile,hashlib,json,collections,numpy as np
from PIL import Image
from io import BytesIO
from scipy.spatial.transform import Rotation
import os
R=Path(os.environ['ANIMAKE_Q3E47_REPO']);S=Path(os.environ['ANIMAKE_Q3E47_SRC']);sys.path[:0]=[os.environ['ANIMAKE_Q3E47_DEPS'],str(R)]
from donor_probe import FBX,text,properties,polies,components
from base.qa.render_views import Camera,raster
D=Path(__file__).resolve().parent;Z=S/'private/akane_ver1.0.zip';sha=lambda b:hashlib.sha256(b).hexdigest()
KEYS=('hair_ahoge_long','hair_ahoge_short');TRAIN=(0,90);HELD=(-65,-35,35,65,135);NTRAIN=448;NHELD=512
SPAN=.26;HEAD_CENTER=(0,1.34,.025);HEAD_SPAN=.36;LAM=np.round(np.linspace(-.6,.8,141),10)
def hfile(p):return sha(Path(p).read_bytes())
def ah(a):return sha(np.ascontiguousarray(a).tobytes())
def wr(p,o):Path(p).write_text(json.dumps(o,indent=2)+'\n')
def rgb(p):return np.asarray(Image.open(p).convert('RGB'))
def source():
 with zipfile.ZipFile(Z)as z:
  raw=z.read(next(n for n in z.namelist()if n.endswith('/PC_akane.fbx')));tx=z.read(next(n for n in z.namelist()if n.endswith('/EX3_hair.png')))
 assert sha(raw)=='664dddfd2eb1d262cf4925de4c657b789975b236842d73c8b9cc22cf0b9f89f7'
 assert sha(tx)=='8c95df3b7f604d94f51f5406d3aaed91bd44c6f9b1b36b8f2b9553d18f1f7c1b'
 return raw,tx
def neutral(raw,tx):
 f=FBX(raw);objs={int(x.props[0]):x for x in f.tree('Objects').kids if x.props and isinstance(x.props[0],int)};ch=collections.defaultdict(list)
 for c in f.tree('Connections').kids:
  if c.name=='C'and len(c.props)>=3 and isinstance(c.props[1],int)and isinstance(c.props[2],int):ch[c.props[2]].append(c.props[1])
 m=next(x for x in objs.values()if x.name=='Model'and text(x.props[1])=='Hair_ahoge');geo=next(objs[i]for i in ch[m.props[0]]if objs[i].name=='Geometry'and text(objs[i].props[2])=='Mesh')
 p=properties(m);rot=Rotation.from_euler('xyz',p.get('Lcl Rotation',[0,0,0]),degrees=True);scale=np.array(p.get('Lcl Scaling',[1,1,1]));P=rot.apply(geo.value('Vertices').reshape(-1,3)*scale)+np.array(p.get('Lcl Translation',[0,0,0]))
 F=polies(geo.value('PolygonVertexIndex'));T=np.array([[q[0],q[j],q[j+1]]for q in F for j in range(1,len(q)-1)])
 e=set(tuple(sorted((int(a),int(b))))for q in F for a,b in zip(q,np.roll(q,-1)));adj=collections.defaultdict(set)
 for a,b in e:adj[a].add(b);adj[b].add(a)
 poles=[i for i in range(len(P))if len(adj[i])==5];assert len(poles)==2;root=min(poles,key=lambda i:P[i,1]);tip=max(poles,key=lambda i:P[i,1])
 d=np.full(len(P),-1,int);d[root]=0;todo=collections.deque([root])
 while todo:
  i=todo.popleft()
  for j in adj[i]:
   if d[j]==-1:d[j]=d[i]+1;todo.append(j)
 rings=[np.flatnonzero(d==j)for j in range(d.max()+1)];assert [len(x)for x in rings]==[1]+[5]*9+[1]and rings[-1][0]==tip
 C=np.stack([P[x].mean(0)for x in rings]);uv=geo.first('LayerElementUV');U=uv.value('UV').reshape(-1,2);UI=uv.value('UVIndex');U=U[UI if UI is not None else np.arange(sum(map(len,F)))];st=np.r_[0,np.cumsum([len(q)for q in F])[:-1]]
 TU=np.array([[U[o],U[o+j],U[o+j+1]]for q,o in zip(F,st)for j in range(1,len(q)-1)])
 sk=[]
 for si in ch[geo.props[0]]:
  if objs[si].name!='Deformer'or text(objs[si].props[2])!='Skin':continue
  for ci in ch[si]:
   z=objs[ci]
   if z.name!='Deformer'or text(z.props[2])!='Cluster':continue
   ix=z.value('Indexes');w=z.value('Weights')
   if ix is not None and w is not None:sk.append({'name':text(z.props[1]),'I':ah(ix),'W':ah(w)})
 meta={}
 for k in ch[geo.props[0]]:
  if objs[k].name!='Deformer'or text(objs[k].props[2])!='BlendShape':continue
  for j in ch[k]:
   if objs[j].name!='Deformer'or text(objs[j].props[1])not in KEYS:continue
   o=next(objs[i]for i in ch[j]if objs[i].name=='Geometry');ix=o.value('Indexes')
   meta[text(objs[j].props[1])]={'rows':len(ix),'rowSHA':sha(np.asarray(ix,dtype='<i8').tobytes()),'all100':bool(np.all(np.asarray(objs[j].value('FullWeights'))==100)),'all47':bool(np.array_equal(np.sort(ix),np.arange(len(P))))}
 assert len(P)==47 and len(T)==90
 tex=np.asarray(Image.open(BytesIO(tx)).convert('RGB'));center=(P.min(0)+P.max(0))/2
 return {'P':P,'T':T,'UV':TU,'stations':d,'C':C,'center':center,'tex':tex}, {'nativeSkinClusterHashes':sk,'actualSourceSparseMetadataOnly':meta}
def deformed(m,arm,lam):
 P=m['P'];C=m['C'];s=m['stations'];root=C[0];axis=(C[-1]-root)/np.linalg.norm(C[-1]-root)
 if arm=='A':return P+float(lam)*((P-root)@axis)[:,None]*axis
 if arm=='B':return P+float(lam)*(C[s]-root)
 raise ValueError('arm')
def draw_isolated(m,p,y,n):
 cam=Camera(m['center'],SPAN,y,0,(n,n));h,bc,dep=raster(cam(p),m['T'],cam.size,one_sided=False);ok=h>=0;im=np.full((n,n,3),240,np.uint8)
 tx=m['tex'];u=np.einsum('ni,nij->nj',bc[ok],m['UV'][h[ok]]);x=np.clip(np.floor(u[:,0]*tx.shape[1]).astype(int),0,tx.shape[1]-1);z=np.clip(np.floor((1-u[:,1])*tx.shape[0]).astype(int),0,tx.shape[0]-1);im[ok]=tx[z,x]
 return im,ok
def read_cache(p):
 with np.load(p,allow_pickle=False)as x:return {k:x[k]for k in x.files}
def mask(a):return np.any(a!=240,axis=2)
def iou(a,b):
 return float((a&b).sum()/max((a|b).sum(),1))
