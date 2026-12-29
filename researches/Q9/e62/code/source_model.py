"""Original PC source neutral P/I/UV/N/skin and known actual Hair_front inputs only; hidden pin Shape Vertices never extracted."""
from pathlib import Path
import sys,zipfile,hashlib,json,collections,numpy as np
from scipy.spatial.transform import Rotation
from PIL import Image
from io import BytesIO
import os
R=Path(os.environ['ANIMAKE_Q9E62_REPO']);S=Path(os.environ['ANIMAKE_Q9E62_SRC']);sys.path[:0]=[os.environ['ANIMAKE_Q9E62_DEPS'],str(R)]
from donor_probe import FBX,text,properties,polies,components
from base.qa.render_views import Camera,raster
D=Path(__file__).resolve().parent;Z=S/'private/akane_ver1.0.zip';sha=lambda x:hashlib.sha256(x).hexdigest()
KEYS=('hair_front_R_short','hair_front_R_big');YAW=(0,-35,35,-75,75,-135,135,180);N=512;HCENTER=(0,1.34,.025);HSPAN=.36
SCENE=('Body','Hair_ahoge','Hair_back','Hair_front','Hair_side','C_hairpin')
def wr(p,x):Path(p).write_text(json.dumps(x,indent=2)+'\n')
def hfile(p):return sha(Path(p).read_bytes())
def ah(a):return sha(np.ascontiguousarray(a).tobytes())
def raw_source():
 with zipfile.ZipFile(Z)as z:
  raw=z.read(next(n for n in z.namelist()if n.endswith('/PC_akane.fbx')));tx=[z.read(next(n for n in z.namelist()if n.endswith('/'+k)))for k in ('EX3_Body1.png','EX3_hair.png','EX3_clothes.png')]
 assert sha(raw)=='664dddfd2eb1d262cf4925de4c657b789975b236842d73c8b9cc22cf0b9f89f7'
 return raw,tx
def load_known(raw):
 fb=FBX(raw);objs={x.props[0]:x for x in fb.tree('Objects').kids if x.props and isinstance(x.props[0],int)}
 inc=collections.defaultdict(list);out=collections.defaultdict(list)
 for n in fb.tree('Connections').kids:
  if n.name=='C'and len(n.props)>=3 and all(isinstance(x,int)for x in n.props[1:3]):
   a,b=n.props[1:3];inc[b].append(a);out[a].append(b)
 def kids(k,name,sub=None):return [objs[i]for i in inc[k]if i in objs and objs[i].name==name and(sub is None or text(objs[i].props[2])==sub)]
 result={}
 for i,g in objs.items():
  if g.name!='Geometry'or text(g.props[2])!='Mesh':continue
  m=[objs[k]for k in out[i]if k in objs and objs[k].name=='Model'][0];name=text(m.props[1])
  if name not in SCENE:continue
  p=properties(m);assert not any(k in p for k in ('GeometricTranslation','GeometricRotation','GeometricScaling','PreRotation','PostRotation'))
  rot=Rotation.from_euler('xyz',p.get('Lcl Rotation',[0,0,0]),degrees=True);scale=np.array(p.get('Lcl Scaling',[1,1,1]));translation=np.array(p.get('Lcl Translation',[0,0,0]))
  P=rot.apply(g.value('Vertices').reshape(-1,3)*scale)+translation;F=polies(g.value('PolygonVertexIndex'));T=np.array([[q[0],q[j],q[j+1]]for q in F for j in range(1,len(q)-1)])
  ma=g.first('LayerElementMaterial').value('Materials');ma=np.repeat(ma,len(F))if len(ma)==1 else ma;TM=np.repeat(ma,[len(q)-2 for q in F])
  uv=g.first('LayerElementUV');U=uv.value('UV').reshape(-1,2);UI=uv.value('UVIndex')
  if UI is None:UI=np.arange(sum(map(len,F)))
  U=U[UI].reshape(-1,2);start=np.r_[0,np.cumsum([len(q)for q in F])[:-1]]
  TU=np.array([[U[o],U[o+j],U[o+j+1]]for q,o in zip(F,start)for j in range(1,len(q)-1)])
  nl=g.first('LayerElementNormal');NN=nl.value('Normals').reshape(-1,3);NI=nl.value('NormalsIndex')
  if NI is None:NI=np.arange(sum(map(len,F)))
  N0=None
  if text(nl.value('MappingInformationType'))=='ByPolygonVertex'and len(NI)==sum(map(len,F)):
   NN=rot.apply(NN[NI]/scale);N0=np.array([[NN[o],NN[o+j],NN[o+j+1]]for q,o in zip(F,start)for j in range(1,len(q)-1)])
  sk=[]
  for si in kids(i,'Deformer','Skin'):
   for c in kids(si.props[0],'Deformer','Cluster'):
    ix=c.value('Indexes');w=c.value('Weights')
    if ix is not None and w is not None:sk.append((text(c.props[1]),ix,w))
  known={};sparse={}
  for b in kids(i,'Deformer','BlendShape'):
   for c in kids(b.props[0],'Deformer','BlendShapeChannel'):
    key=text(c.props[1])
    if key not in KEYS:continue
    for s in kids(c.props[0],'Geometry','Shape'):
     ix=s.value('Indexes');assert ix is not None;sparse[key]={'rowSHA':sha(np.asarray(ix,dtype='<i8').tobytes()),'fullWeights':np.asarray(c.value('FullWeights')).tolist(),'rowCount':len(ix)}
     if name=='Hair_front':
      # Known actual native host input only; never read C_hairpin selected shape displacement.
      v=s.value('Vertices');a=np.zeros_like(P);a[ix]=rot.apply(v.reshape(-1,3)*scale);known[key]=a
  result[name]={'P':P,'T':T,'F':F,'UV':TU,'N':N0,'TM':TM,'skin':sk,'knownHost':known,'sparse':sparse}
 assert set(result)==set(SCENE) and not result['C_hairpin']['knownHost'] and set(result['Hair_front']['knownHost'])==set(KEYS)
 return result
def digest(q):
 return {'P':ah(q['P']),'I':ah(q['T']),'UV':ah(q['UV']),'N':ah(q['N'])if q['N']is not None else None,'TM':ah(q['TM']),'nativeSkinClusterRows':[{'name':x,'I':ah(i),'W':ah(w)}for x,i,w in q['skin']]}
def scene(g,key,pinP):
 b=g['Body'];cc=components(b['P'],b['F']);ts=np.r_[0,np.cumsum([len(q)-2 for q in b['F']])];IDS=(0,2,3,5,8,9,13,14,17,18,31,34,35,52)
 ti=np.concatenate([np.concatenate([np.arange(ts[k],ts[k+1])for k in cc[i]['rawFaceIndices']])for i in IDS])
 parts=[('Body',ti,b['TM'][ti])]+[(k,np.arange(len(g[k]['T'])),np.ones(len(g[k]['T']),int))for k in ('Hair_ahoge','Hair_back','Hair_front','Hair_side')]
 P=[];F=[];UV=[];M=[];owner=[];off=0
 for name,tri,ma in parts:
  z=g[name];x=z['P']+(z['knownHost'][key]if name=='Hair_front'and key else 0)
  P.append(x);F.append(z['T'][tri]+off);UV.append(z['UV'][tri]);M.append(ma);owner.append(np.full(len(tri),False));off+=len(x)
 hostP=np.vstack(P);hostF=np.vstack(F);nF=len(hostF)
 z=g['C_hairpin'];P.append(pinP);F.append(z['T']+off);UV.append(z['UV']);M.append(np.full(len(z['T']),2,int));owner.append(np.full(len(z['T']),True))
 return np.vstack(P),np.vstack(F),np.concatenate(UV),np.concatenate(M),np.concatenate(owner),hostP,hostF,nF
def render(sc,tex,y,center,span,n=N):
 p,f,u,ma,ow,*_=sc;cam=Camera(center,span,y,0,(n,n));h,c,d=raster(cam(p),f,cam.size,one_sided=False);ok=h>=0;im=np.full((n,n,3),240,np.uint8)
 for k,t in enumerate(tex):
  v=ok&(ma[np.maximum(h,0)]==k);uv=np.einsum('ni,nij->nj',c[v],u[h[v]]);x=np.clip(np.floor(uv[:,0]*t.shape[1]).astype(int),0,t.shape[1]-1);z=np.clip(np.floor((1-uv[:,1])*t.shape[0]).astype(int),0,t.shape[0]-1);im[v]=t[z,x]
 return im,ok&ow[np.maximum(h,0)]
def textures(tx):return [np.asarray(Image.open(BytesIO(x)).convert('RGB'))for x in tx]
def kabsch(X,Y):
 cx=X.mean(0);cy=Y.mean(0);cov=(X-cx).T@(Y-cy);u,s,v=np.linalg.svd(cov);D0=np.diag([1.,1.,float(np.linalg.det(u@v))]);rot=u@D0@v
 assert np.allclose(rot.T@rot,np.eye(3),atol=1e-12)and abs(np.linalg.det(rot)-1)<1e-12
 return cx,cy,rot,s
