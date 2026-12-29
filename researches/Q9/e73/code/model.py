"""Actual native original Akane PC body→inner→outer source layer contract.
Target-only neutral/metadata path never accesses target C_jacket Shape Vertices."""
from pathlib import Path
import sys,zipfile,tarfile,json,hashlib,collections,numpy as np
from scipy.spatial.transform import Rotation
from PIL import Image
from io import BytesIO
S=Path('${ANIMAKE_AUTHORIZED_SIROINO_SOURCE_ROOT}');R=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path[:0]=[str(S),str(R/'researches/Q9/e6'),str(R)]
from donor_probe import FBX,text,properties,polies,components,patch_assets
from geometry import closest_many,frame
from base.qa.render_views import Camera,raster
D=Path(__file__).resolve().parent;KEYS=('Breasts_L','Breasts_LL','Breasts_LLL');NAMES=('SiroinoSotai_PC','C_inner','C_jacket');YAWS=(-65,-35,0,35,65);N=512
sha=lambda b:hashlib.sha256(b).hexdigest()
def ah(a):return sha(np.ascontiguousarray(a).tobytes())
def hf(p):return sha(Path(p).read_bytes())
def wr(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def raw():
 A=patch_assets()[0]['PC_akane.fbx'];assert sha(A)=='6dc8bfd74835e482f625a6a27843d2780a898153fef5a0a51de060bfe476e926'
 Z=S/'private/Akane_1.1_patch.zip';paths={};data={}
 with zipfile.ZipFile(Z)as z,z.open(z.namelist()[0])as f,tarfile.open(fileobj=f,mode='r|gz')as t:
  for m in t:
   if not m.isfile():continue
   k,_,ext=m.name.partition('/')
   if ext=='pathname'and m.size<8192:paths[k]=t.extractfile(m).read().decode(errors='replace')
   if ext=='asset'and 0<m.size<20*2**20:
    a=t.extractfile(m).read()
    if a.startswith(b'\x89PNG\r\n\x1a\n'):data[k]=a
 T={}
 for k,n in [('SiroinoSotai_PC','EX3_Body2(SiroinoSotai).png'),('C_inner','C_undertights.png'),('C_jacket','EX3_clothes.png')]:
  a=next(v for i,v in data.items()if paths[i].endswith('/'+n));T[k]={'name':n,'sha':sha(a),'RGBA':np.asarray(Image.open(BytesIO(a)).convert('RGBA'))}
 assert [T[n]['sha']for n in NAMES]==['a2db5b41c1baa8267b1c0f4736c8726e03d8fe773b9cdfe654c77498e270c0ed','1f4bfce4d4eb2e7d2a12fae0073b5aaca078d468775bee8d4db783355f156ae5','bff2f7e8d32a0b84c26624202e9c4d07f70bc904beaa3e5a691c870547a36406']
 return A,T
def load(A,target=False):
 f=FBX(A);objs={x.props[0]:x for x in f.tree('Objects').kids if x.props and isinstance(x.props[0],int)};inc=collections.defaultdict(list)
 for n in f.tree('Connections').kids:
  if n.name=='C'and len(n.props)>=3 and all(isinstance(x,int)for x in n.props[1:3]):inc[n.props[2]].append(n.props[1])
 def kids(i,k,s=None):return [objs[j]for j in inc[i]if j in objs and objs[j].name==k and(s is None or text(objs[j].props[2])==s)]
 result={}
 for name in NAMES:
  m=next(x for x in objs.values()if x.name=='Model'and text(x.props[1])==name);g=kids(m.props[0],'Geometry','Mesh')[0];p=properties(m);rot=Rotation.from_euler('xyz',p.get('Lcl Rotation',[0,0,0]),degrees=True);sc=np.array(p.get('Lcl Scaling',[1,1,1]));P=rot.apply(g.value('Vertices').reshape(-1,3)*sc)+np.array(p.get('Lcl Translation',[0,0,0]));F=polies(g.value('PolygonVertexIndex'));T=np.array([[q[0],q[j],q[j+1]]for q in F for j in range(1,len(q)-1)])
  uv=g.first('LayerElementUV');u=uv.value('UV').reshape(-1,2);ix=uv.value('UVIndex');u=u[ix if ix is not None else np.arange(sum(map(len,F)))];st=np.r_[0,np.cumsum([len(q)for q in F])[:-1]];UV=np.array([[u[o],u[o+j],u[o+j+1]]for q,o in zip(F,st)for j in range(1,len(q)-1)])
  nl=g.first('LayerElementNormal');N0=nl.value('Normals').reshape(-1,3);NI=nl.value('NormalsIndex');NI=NI if NI is not None else np.arange(sum(map(len,F)));assert text(nl.value('MappingInformationType'))=='ByPolygonVertex' and len(NI)==sum(map(len,F));N0=rot.apply(N0[NI]/sc);N0=np.array([[N0[o],N0[o+j],N0[o+j+1]]for q,o in zip(F,st)for j in range(1,len(q)-1)])
  skins=[];meta={};sh={};mt=kids(m.props[0],'Material');assert len(mt)==1;tx=[text(v.value('Media'))for v in kids(mt[0].props[0],'Texture')]
  for s in kids(g.props[0],'Deformer','Skin'):
   for cl in kids(s.props[0],'Deformer','Cluster'):
    ix=cl.value('Indexes');w=cl.value('Weights');bl=kids(cl.props[0],'Model')[0]
    if ix is not None and w is not None:skins.append({'cluster':text(cl.props[1]),'bone':text(bl.props[1]),'I':ah(ix),'W':ah(w),'bind':ah(cl.value('TransformLink')),'meshTransform':ah(cl.value('Transform'))})
  for b in kids(g.props[0],'Deformer','BlendShape'):
   for c in kids(b.props[0],'Deformer','BlendShapeChannel'):
    k=text(c.props[1])
    if k not in KEYS:continue
    srcs=kids(c.props[0],'Geometry','Shape');assert len(srcs)==1;ss=srcs[0];ix=ss.value('Indexes');w=np.asarray(c.value('FullWeights'));assert len(ix)==len(np.unique(ix)) and ix.min()>=0 and ix.max()<len(P) and np.all(w==100)
    meta[k]={'actualSourceSparseIndicesSHA':ah(ix),'actualSourceSparseRows':len(ix),'actualSourceFullWeight100':True}
    if name!='C_jacket' or target:
     d=np.zeros_like(P);d[ix]=rot.apply(ss.value('Vertices').reshape(-1,3)*sc);assert np.isfinite(d).all();sh[k]=d
  assert set(meta)==set(KEYS)
  result[name]={'P':P,'F':F,'T':T,'UV':UV,'N':N0,'sourceSkin':skins,'sourceMaterial':text(mt[0].props[1]),'sourceTextureNames':tx,'metadata':meta,'shapes':sh}
 assert bool(result['C_jacket']['shapes'])==target
 return result
def attrs(g):return {n:{k:ah(v[k])for k in ('P','T','UV','N')}|{'skin':v['sourceSkin'],'material':v['sourceMaterial'],'sourceTextures':v['sourceTextureNames'],'sourceMetadata':v['metadata']} for n,v in g.items()}
def main_comp(g):
 v=components(g['P'],g['F'])[0];ts=np.r_[0,np.cumsum([len(q)-2 for q in g['F']])];ix=np.concatenate([np.arange(ts[k],ts[k+1])for k in v['rawFaceIndices']]);return np.asarray(v['rawVIndices']),np.asarray(ix),v
def neutral_links(g):
 a,b,c=[g[k]for k in NAMES];V,T,cc=main_comp(c);_,it,ic=main_comp(b);p=c['P'][V]
 assert len(V)==797 and len(T)==1546 and cc['boundaryEdges']==70 and len(it)==3506
 L={}
 for name,host,F in [('body',a,a['T']),('inner',b,b['T'][it])]:
  i,ba,h,d=closest_many(host['P'],F,p);tri=host['P'][F[i]];offset=np.einsum('nji,nj->ni',frame(tri),p-h);assert np.isfinite(offset).all()and np.max(np.linalg.norm(h+np.einsum('nij,nj->ni',frame(tri),offset)-p,axis=1))<1e-8
  L[name]={'f':F[i],'bary':ba,'offset':offset,'dist':d}
 W=np.clip((L['body']['dist']-L['inner']['dist']-.0005)/.0025,0.,1.);W=W*W*(3-2*W);W[L['inner']['dist']>.06]=0.
 assert (W>0).sum()==348 and (W==1).sum()==326
 return V,T,L,W
def camera(g,V):
 P=g['C_jacket']['P'][V];return (P.min(0)+P.max(0))/2,float(1.3*np.ptp(P,axis=0).max())
def render(g,tex,poses,center,span,y,mainT):
 ps=[];ts=[];uv=[];O=[];M=[];n=0
 for i,k in enumerate(NAMES):
  v=g[k];ps.append(poses[k]);ts.append(v['T']+n);uv.append(v['UV']);O.extend([i]*len(v['T']));u=np.zeros(len(v['T']),bool)
  if k=='C_jacket':u[mainT]=True
  M.extend(u.tolist());n+=len(v['P'])
 P=np.vstack(ps);T=np.vstack(ts);uv=np.vstack(uv);O=np.asarray(O);M=np.asarray(M);c=Camera(center,span,y,0,(N,N));h,b,dep=raster(c(P),T,c.size,one_sided=False);ok=h>=0;rgb=np.full((N,N,3),240,np.uint8);bad={}
 for i,k in enumerate(NAMES):
  m=ok&(O[np.maximum(h,0)]==i);u=np.einsum('ni,nij->nj',b[m],uv[h[m]]);a=tex[k]['RGBA'];x=np.clip(np.floor(u[:,0]*a.shape[1]).astype(int),0,a.shape[1]-1);z=np.clip(np.floor((1-u[:,1])*a.shape[0]).astype(int),0,a.shape[0]-1);p=a[z,x];rgb[m]=p[:,:3];bad[k]={'winningPixels':len(p),'alphaNot255':int((p[:,3]!=255).sum())}
 mo=ok&M[np.maximum(h,0)]
 return rgb,mo,ok,bad
