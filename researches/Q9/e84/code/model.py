"""Actual original patched Akane Mobile source. Dedicated selected unilateral vs held bilateral fields."""
from pathlib import Path
import sys,hashlib,json,collections,numpy as np
from scipy.spatial.transform import Rotation
S=Path('ANIMAKE_LOCAL_PATHS/e84/p004');R=Path('ANIMAKE_LOCAL_PATHS/e84/p001');sys.path[:0]=[str(S),str(R)]
from donor_probe import FBX,text,properties,polies,components,patch_assets
from base.qa.render_views import Camera,raster,clay
D=Path(__file__).resolve().parent
TARGETS=('Shoulder_OFF','UpperArm_OFF')
FAMILIES=('Shoulder_OFF','UpperArm_OFF','Elbow_OFF','LowerArm_OFF','Wrist_OFF','Hand_OFF','UpperLeg_01_OFF','UpperLeg_02_OFF','Knee_OFF','LowerLeg_01_OFF','LowerLeg_02_OFF','Foot_OFF','Toe_OFF')
DEV=(-25,25,-110,110);HELD=(-65,-35,0,35,65,145);N=512
sha=lambda b:hashlib.sha256(b).hexdigest()
ah=lambda a:sha(np.ascontiguousarray(a).tobytes())
hf=lambda p:sha(Path(p).read_bytes())
def wr(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def raw():
 assert hf(S/'private/Akane_1.1_patch.zip')=='26b728809cccd7aa3e8c7746a5b0a4c0dd6528cd22b1e80da375bc14348bed36'
 a=patch_assets()[0]['Q_akane.fbx'];assert sha(a)=='0be70b3748068149cc232bf957a6427e2e5b6b19ef67e7046af35ceebb8e71fd';return a
def load(raw,target=False):
 f=FBX(raw);ob={x.props[0]:x for x in f.tree('Objects').kids if x.props and isinstance(x.props[0],int)};inc=collections.defaultdict(list);out=collections.defaultdict(list)
 for x in f.tree('Connections').kids:
  if x.name=='C'and len(x.props)>=3 and all(isinstance(z,int)for z in x.props[1:3]):a,b=x.props[1:3];inc[b].append(a);out[a].append(b)
 def kids(i,k,s=None):return [ob[j]for j in inc[i]if j in ob and ob[j].name==k and(s is None or text(ob[j].props[2])==s)]
 result={}
 for i,g in ob.items():
  if g.name!='Geometry'or text(g.props[2])!='Mesh':continue
  m=[ob[z]for z in out[i]if z in ob and ob[z].name=='Model'][0];name=text(m.props[1]);assert name in ('Body','clothes')
  p=properties(m);rot=Rotation.from_euler('xyz',p.get('Lcl Rotation',[0,0,0]),degrees=True);sc=np.asarray(p.get('Lcl Scaling',[1,1,1]));P=rot.apply(g.value('Vertices').reshape(-1,3)*sc)+np.asarray(p.get('Lcl Translation',[0,0,0]))
  F=polies(g.value('PolygonVertexIndex'));T=np.asarray([[q[0],q[j],q[j+1]]for q in F for j in range(1,len(q)-1)]);start=np.r_[0,np.cumsum([len(q)for q in F])[:-1]]
  uv=g.first('LayerElementUV');u=uv.value('UV').reshape(-1,2);ui=uv.value('UVIndex');u=u[ui if ui is not None else np.arange(sum(map(len,F)))];UV=np.asarray([[u[o],u[o+j],u[o+j+1]]for q,o in zip(F,start)for j in range(1,len(q)-1)])
  nl=g.first('LayerElementNormal');n=nl.value('Normals').reshape(-1,3);ni=nl.value('NormalsIndex');ni=ni if ni is not None else np.arange(sum(map(len,F)));assert text(nl.value('MappingInformationType'))=='ByPolygonVertex'and len(ni)==sum(map(len,F));n=rot.apply(n[ni]/sc);NM=np.asarray([[n[o],n[o+j],n[o+j+1]]for q,o in zip(F,start)for j in range(1,len(q)-1)])
  sk=[]
  for si in kids(i,'Deformer','Skin'):
   for c in kids(si.props[0],'Deformer','Cluster'):
    ix=c.value('Indexes');w=c.value('Weights')
    if ix is None or w is None:continue
    bl=kids(c.props[0],'Model')[0];sk.append({'cluster':text(c.props[1]),'bone':text(bl.props[1]),'I':ah(ix),'W':ah(w),'bind':ah(c.value('TransformLink')),'meshTransform':ah(c.value('Transform'))})
  sh={};tr={};meta={};known={k+'_'+s for k in FAMILIES for s in ('L','R')}
  for b in kids(i,'Deformer','BlendShape'):
   for c in kids(b.props[0],'Deformer','BlendShapeChannel'):
    k=text(c.props[1]);ss=kids(c.props[0],'Geometry','Shape');assert len(ss)==1
    z=ss[0];ix=z.value('Indexes');w=c.value('FullWeights')
    if ix is None:continue
    meta[k]={'nativeSparseIndexSHA':ah(ix),'nativeSparseRows':int(len(ix)),'nativeFullWeightsSHA':ah(w),'nativeFullWeight100':bool(np.all(w==100))}
    if (name=='clothes'and k in known)or(target and k in TARGETS):
     assert len(np.unique(ix))==len(ix)and len(ix)>0 and ix.min()>=0 and ix.max()<len(P)and meta[k]['nativeFullWeight100']
     d=np.zeros_like(P);d[ix]=rot.apply(z.value('Vertices').reshape(-1,3)*sc);assert np.isfinite(d).all()
     if k in known:sh[k]=d
     else:tr[k]=d
  assert set(TARGETS)<=set(meta);assert not tr if not target else set(tr)==set(TARGETS)
  result[name]={'P':P,'F':F,'T':T,'UV':UV,'N':NM,'nativeSkin':sk,'meta':meta,'known':sh,'truth':tr}
 assert set(result)=={'Body','clothes'}and len(result['clothes']['known'])==26 and not result['Body']['known'];return result
def attrs(g):return {name:{k:ah(q[k])for k in ('P','T','UV','N')}|{'nativeSkin':q['nativeSkin'],'nativeKeyMeta':q['meta']}for name,q in g.items()}
def known_overlap(a,b):
 # Equal exact source Float64 bit fields; positive original norm in both. No numerical-tolerance alias decision.
 return np.all(np.ascontiguousarray(a).view(np.uint64)==np.ascontiguousarray(b).view(np.uint64),axis=1)&np.any(a!=0,axis=1)&np.any(b!=0,axis=1)
def scene_render(g,bodyP,clothP,y,center,span,isolated=None):
 b=g['Body'];c=g['clothes']
 if isolated is None:
  P=np.vstack((bodyP,clothP));T=np.vstack((b['T'],c['T']+len(bodyP)));ids=np.arange(len(T))
 else:
  P=clothP;T=c['T'][isolated];ids=np.flatnonzero(isolated)+len(b['T'])
 cam=Camera(center,span,y,0,(N,N));h,bc,d=raster(cam(P),T,cam.size,one_sided=False);true=np.full(h.shape,-1,dtype=np.int64);ok=h>=0;true[ok]=ids[h[ok]]
 return clay(P,T,h,cam),true,d
def local_camera(q,ix):
 p=q['P'][ix];return {'center':((p.min(0)+p.max(0))/2).tolist(),'span':max(.14,float(np.ptp(p,axis=0).max())*4)}
def visible(h,ids):return int(np.isin(h,ids).sum())
