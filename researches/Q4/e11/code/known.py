"""Original Sick source neutral and known individual native inputs only; never extract bilateral VRC target Shape Vertices."""
from pathlib import Path
import sys,zipfile,hashlib,json,collections,numpy as np
from scipy.spatial.transform import Rotation
import os
R=Path(os.environ['ANIMAKE_Q4E11_REPO']);S=Path(os.environ['ANIMAKE_Q4E11_SRC']);sys.path[:0]=[os.environ['ANIMAKE_Q4E11_DEPS'],str(R)]
from donor_probe import FBX,text,properties,polies,components
from base.qa.render_views import Camera
D=Path(__file__).resolve().parent;Z=S/'private/Sick_v1.1.zip';sha=lambda b:hashlib.sha256(b).hexdigest()
MAP={'blink':{'target':'vrc_blink','A':['eyeBlinkLeft','eyeBlinkRight'],'B':['Eye_Blink_L','Eye_Blink_R']},'up':{'target':'vrc_lookup','A':['eyeLookUpLeft','eyeLookUpRight'],'B':['Eye_LookUp_L','Eye_LookUp_R']},'down':{'target':'vrc_lookdown','A':['eyeLookDownLeft','eyeLookDownRight'],'B':['Eye_LookDown_L','Eye_LookDown_R']}}
HELD=(-65,-35,0,35,65);N=512
OPTICS=(12,13,20,21,26,28,30,31,32,35,36,37,38,39,40)
def hfile(p):return sha(Path(p).read_bytes())
def ah(a):return sha(np.ascontiguousarray(a).tobytes())
def wr(p,x):Path(p).write_text(json.dumps(x,indent=2)+'\n')
def raw_source():
 with zipfile.ZipFile(Z)as z:raw=z.read(next(n for n in z.namelist()if n.endswith('/Sick.fbx')));tx=z.read(next(n for n in z.namelist()if n.endswith('/Face_Color.png')))
 assert sha(raw)=='320ed1613cef3ff2aba3445ece04839eb4ff9d210a00071d13f809d795a2c074'and sha(tx)=='acea5e291caf5875340005f9473770912449bfac8e07d62bad7a23fed59b943d'
 return raw,tx
def load_known(raw):
 fb=FBX(raw);objs={x.props[0]:x for x in fb.tree('Objects').kids if x.props and isinstance(x.props[0],int)};ch=collections.defaultdict(list)
 for n in fb.tree('Connections').kids:
  if n.name=='C'and len(n.props)>=3 and all(isinstance(x,int)for x in n.props[1:3]):ch[n.props[2]].append(n.props[1])
 def kids(k,name,sub=None):return [objs[i]for i in ch[k]if i in objs and objs[i].name==name and(sub is None or text(objs[i].props[2])==sub)]
 m=next(x for x in objs.values()if x.name=='Model'and text(x.props[1])=='Body');geo=kids(m.props[0],'Geometry','Mesh')[0]
 p=properties(m);assert not any(k in p for k in ('GeometricTranslation','GeometricRotation','GeometricScaling','PreRotation','PostRotation'))
 rot=Rotation.from_euler('xyz',p.get('Lcl Rotation',[0,0,0]),degrees=True);scale=np.array(p.get('Lcl Scaling',[1,1,1]));P=rot.apply(geo.value('Vertices').reshape(-1,3)*scale)+np.array(p.get('Lcl Translation',[0,0,0]))
 F=polies(geo.value('PolygonVertexIndex'));T=np.array([[q[0],q[j],q[j+1]]for q in F for j in range(1,len(q)-1)])
 ma=geo.first('LayerElementMaterial').value('Materials');ma=np.repeat(ma,len(F))if len(ma)==1 else ma;TM=np.repeat(ma,[len(q)-2 for q in F]);uv=geo.first('LayerElementUV');U=uv.value('UV').reshape(-1,2);UI=uv.value('UVIndex')
 if UI is None:UI=np.arange(sum(map(len,F)))
 U=U[UI].reshape(-1,2);start=np.r_[0,np.cumsum([len(q)for q in F])[:-1]];TU=np.array([[U[o],U[o+j],U[o+j+1]]for q,o in zip(F,start)for j in range(1,len(q)-1)])
 nl=geo.first('LayerElementNormal');NN=nl.value('Normals').reshape(-1,3);NI=nl.value('NormalsIndex')
 if NI is None:NI=np.arange(sum(map(len,F)))
 assert text(nl.value('MappingInformationType'))=='ByPolygonVertex'and len(NI)==sum(map(len,F));NN=rot.apply(NN[NI]/scale);N0=np.array([[NN[o],NN[o+j],NN[o+j+1]]for q,o in zip(F,start)for j in range(1,len(q)-1)])
 sk=[]
 for si in kids(geo.props[0],'Deformer','Skin'):
  for c in kids(si.props[0],'Deformer','Cluster'):
   ix=c.value('Indexes');w=c.value('Weights')
   if ix is not None and w is not None:sk.append((text(c.props[1]),ix,w))
 inputs={k for v in MAP.values()for a in ('A','B')for k in v[a]};targets={v['target']for v in MAP.values()};known={};meta={}
 for b in kids(geo.props[0],'Deformer','BlendShape'):
  for c in kids(b.props[0],'Deformer','BlendShapeChannel'):
   k=text(c.props[1])
   if k not in inputs|targets:continue
   s=kids(c.props[0],'Geometry','Shape')[0];ix=s.value('Indexes');meta[k]={'sourceActualSparseRows':len(ix),'actualSourceSparseIDSHA':sha(np.asarray(ix,dtype='<i8').tobytes()),'actualSourceFullWeightsAll100':bool(np.all(np.asarray(c.value('FullWeights'))==100))}
   if k in inputs:
    # Known actual source unilateral inputs only. Target bilateral Vertex arrays never requested.
    v=s.value('Vertices');a=np.zeros_like(P);a[ix]=rot.apply(v.reshape(-1,3)*scale);known[k]=a
 assert set(known)==inputs and len(P)==10286 and len(T)==18234 and np.array_equal(np.bincount(TM),[12332,5902])
 cc=components(P,F);ts=np.r_[0,np.cumsum([len(q)-2 for q in F])];tids={i:np.concatenate([np.arange(ts[k],ts[k+1])for k in c['rawFaceIndices']])for i,c in enumerate(cc)}
 optv=np.unique(np.concatenate([cc[i]['rawVIndices']for i in OPTICS]));optt=np.unique(np.concatenate([tids[i]for i in OPTICS]));g0=P[cc[0]['rawVIndices']];center=(g0.min(0)+g0.max(0))/2;span=float(np.ptp(g0,axis=0).max()*1.2)
 return {'P':P,'T':T,'UV':TU,'N':N0,'TM':TM,'F':F,'skin':sk,'known':known,'meta':meta,'optV':optv,'optT':optt,'center':center,'span':span,'opticComponents':[{'nativeComponentID':int(i),'V':len(cc[i]['rawVIndices']),'T':len(tids[i])}for i in OPTICS]}
def digest(g):
 return {k:ah(g[k])for k in ('P','T','UV','N','TM','optV','optT')}|{'skinSourceClusterHashes':[{'name':k,'I':ah(i),'W':ah(w)}for k,i,w in g['skin']]}
def roi(g,state,y):
 # Fixed actual known neutral eye/optic and known input-support region; no target P. Full actual head camera.
 r=MAP[state];idx=np.zeros(len(g['P']),bool);idx[g['optV']]=True
 for arm in ('A','B'):
  for k in r[arm]:idx|=np.linalg.norm(g['known'][k],axis=1)>1e-7
 p=Camera(g['center'],g['span'],y,0,(N,N))(g['P'][idx])[:,:2];lo=np.maximum(np.floor(p.min(0)-16).astype(int),0);hi=np.minimum(np.ceil(p.max(0)+16).astype(int),N)
 return [int(lo[0]),int(lo[1]),int(hi[0]),int(hi[1])]
def freeze_input_active(g,state):
 r=MAP[state];out=np.zeros(len(g['P']),bool)
 for a in ('A','B'):
  for k in r[a]:out|=np.linalg.norm(g['known'][k],axis=1)>1e-7
 return out
