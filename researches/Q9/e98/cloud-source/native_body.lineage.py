"""Actual authorized CC0 Akane PC1.1 native body Hand_M source. Dedicated neutral and isolated true target decode."""
from pathlib import Path
import sys,hashlib,json,collections,numpy as np
from scipy.spatial.transform import Rotation
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from PIL import Image
S=Path('private-replay/siroinosotai-source');R=Path('private-replay/animake-repo');sys.path[:0]=[str(S),str(R)]
from donor_probe import FBX,text,properties,polies,patch_assets
from base.qa.render_views import Camera,raster,clay
D=Path(__file__).resolve().parent
KEYS=('Hand_M',);N=768;CENTER=(.56,1.115,.02);SPAN=.21
BOUND=(1.164,1.230);CORE=(1.172,1.223)
STATIONS=(1.170,1.188,1.206,1.224);NEUTRAL_KNOTS=tuple(np.linspace(*BOUND,17))
TRAIN=(0,90);HELD=(-135,-65,-35,35,65,135)
sha=lambda b:hashlib.sha256(b).hexdigest()
ah=lambda a:sha(np.ascontiguousarray(a).tobytes())
hf=lambda p:sha(Path(p).read_bytes())
def wr(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def raw():
 assert hf(S/'private/Akane_1.1_patch.zip')=='26b728809cccd7aa3e8c7746a5b0a4c0dd6528cd22b1e80da375bc14348bed36'
 a=patch_assets()[0]['PC_akane.fbx'];assert sha(a)=='6dc8bfd74835e482f625a6a27843d2780a898153fef5a0a51de060bfe476e926';return a
def load(a,target=False):
 f=FBX(a);ob={x.props[0]:x for x in f.tree('Objects').kids if x.props and isinstance(x.props[0],int)};inc=collections.defaultdict(list)
 for x in f.tree('Connections').kids:
  if x.name=='C'and len(x.props)>=3 and all(isinstance(z,int)for z in x.props[1:3]):inc[x.props[2]].append(x.props[1])
 def kids(i,n,s=None):return [ob[j]for j in inc[i]if j in ob and ob[j].name==n and(s is None or text(ob[j].props[2])==s)]
 m=next(x for x in ob.values()if x.name=='Model'and text(x.props[1])=='SiroinoSotai_PC');g=kids(m.props[0],'Geometry','Mesh')[0];p=properties(m);rot=Rotation.from_euler('xyz',p.get('Lcl Rotation',[0,0,0]),degrees=True);sc=np.asarray(p.get('Lcl Scaling',[1,1,1]));P=rot.apply(g.value('Vertices').reshape(-1,3)*sc)+np.asarray(p.get('Lcl Translation',[0,0,0]));F=polies(g.value('PolygonVertexIndex'));T=np.asarray([[q[0],q[j],q[j+1]]for q in F for j in range(1,len(q)-1)]);st=np.r_[0,np.cumsum([len(q)for q in F])[:-1]]
 uv=g.first('LayerElementUV');u=uv.value('UV').reshape(-1,2);ui=uv.value('UVIndex');u=u[ui if ui is not None else np.arange(sum(map(len,F)))];UV=np.asarray([[u[o],u[o+j],u[o+j+1]]for q,o in zip(F,st)for j in range(1,len(q)-1)])
 nl=g.first('LayerElementNormal');n=nl.value('Normals').reshape(-1,3);ni=nl.value('NormalsIndex');ni=ni if ni is not None else np.arange(sum(map(len,F)));assert text(nl.value('MappingInformationType'))=='ByPolygonVertex'and len(ni)==sum(map(len,F));n=rot.apply(n[ni]/sc);NM=np.asarray([[n[o],n[o+j],n[o+j+1]]for q,o in zip(F,st)for j in range(1,len(q)-1)])
 meta={};truth={};skin=[];nativeWeights={}
 for b in kids(g.props[0],'Deformer','BlendShape'):
  for c in kids(b.props[0],'Deformer','BlendShapeChannel'):
   k=text(c.props[1]);ss=kids(c.props[0],'Geometry','Shape');assert len(ss)==1;s=ss[0];ix=s.value('Indexes');w=c.value('FullWeights')
   if ix is None:continue
   meta[k]={'originalSparseIndexSHA':ah(ix),'originalSparseCount':int(len(ix)),'originalFullWeightsSHA':ah(w),'originalFullWeight100':bool(np.all(w==100))}
   if target and k in KEYS:
    assert len(np.unique(ix))==len(ix)and ix.min()>=0 and ix.max()<len(P)and meta[k]['originalFullWeight100']
    q=np.zeros_like(P);q[ix]=rot.apply(s.value('Vertices').reshape(-1,3)*sc);assert np.isfinite(q).all();truth[k]=q
 for s in kids(g.props[0],'Deformer','Skin'):
  for c in kids(s.props[0],'Deformer','Cluster'):
   ix=c.value('Indexes');w=c.value('Weights');bl=kids(c.props[0],'Model')[0]
   if ix is not None and w is not None:
    name=text(bl.props[1]);assert name not in nativeWeights and len(ix)==len(w) and len(np.unique(ix))==len(ix)
    d=np.zeros(len(P),float);d[ix]=w;nativeWeights[name]=d
    skin.append({'cluster':text(c.props[1]),'bone':name,'I':ah(ix),'W':ah(w),'bind':ah(c.value('TransformLink')),'meshTransform':ah(c.value('Transform'))})
 assert (len(P),len(T))==(8435,16732)and set(KEYS)<=set(meta)and (set(truth)==set(KEYS)if target else not truth)
 return {'P':P,'T':T,'UV':UV,'N':NM,'meta':meta,'nativeSkin':skin,'nativeWeights':nativeWeights,'truth':truth}
def attrs(g):return {k:ah(g[k])for k in ('P','T','UV','N')}|{'nativeSkin':g['nativeSkin'],'nativeKeyMeta':g['meta']}
