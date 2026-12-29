"""Actual authorized CC0 Akane PC1.1 native Body neck. Dedicated neutral vs isolated actual author target field decode."""
from pathlib import Path
import sys,hashlib,json,collections,numpy as np
from scipy.spatial.transform import Rotation
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from PIL import Image
S=Path('ANIMAKE_LOCAL_PATHS/e90/p005');R=Path('ANIMAKE_LOCAL_PATHS/e90/p001');sys.path[:0]=[str(S),str(R)]
from donor_probe import FBX,text,properties,polies,patch_assets
from base.qa.render_views import Camera,raster,clay
D=Path(__file__).resolve().parent
KEYS=('Neck_Slim','Neck_M');N=768;CENTER=(0.,1.197,.015);SPAN=.145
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
 meta={};truth={};skin=[]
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
   if ix is not None and w is not None:skin.append({'cluster':text(c.props[1]),'bone':text(bl.props[1]),'I':ah(ix),'W':ah(w),'bind':ah(c.value('TransformLink')),'meshTransform':ah(c.value('Transform'))})
 assert (len(P),len(T))==(8435,16732)and set(KEYS)<=set(meta)and (set(truth)==set(KEYS)if target else not truth)
 return {'P':P,'T':T,'UV':UV,'N':NM,'meta':meta,'nativeSkin':skin,'truth':truth}
def attrs(g):return {k:ah(g[k])for k in ('P','T','UV','N')}|{'nativeSkin':g['nativeSkin'],'nativeKeyMeta':g['meta']}
def cam(y):return Camera(CENTER,SPAN,y,0,(N,N))
def render(g,P,y):
 c=cam(y);h,_,d=raster(c(P),g['T'],c.size,one_sided=False);return h,d
def exact_section(P,T,y):
 tri=P[T];s=[]
 for t in tri[(tri[:,:,1].min(1)<y)&(tri[:,:,1].max(1)>y)]:
  z=[]
  for a,b in zip(t,np.roll(t,1,axis=0)):
   if min(a[1],b[1])<y<max(a[1],b[1]):z.append((a+(b-a)*((y-a[1])/(b[1]-a[1])))[[0,2]])
  if len(z)==2:s.append(z)
 a=np.asarray(s);p=a.reshape(-1,2);assert len(a)>2
 uu,ii=np.unique(np.rint(p/1e-7).astype(np.int64),axis=0,return_inverse=True);e=ii.reshape(-1,2);deg=np.bincount(e.ravel());cc,_=connected_components(coo_matrix((np.ones(len(e)),(e[:,0],e[:,1])),shape=(len(uu),len(uu))),directed=False)
 lo=p.min(0);hi=p.max(0);c=(lo+hi)/2;A=a[:,0]-c;B=a[:,1]-c;counts=[]
 for th in np.linspace(0,2*np.pi,72,endpoint=False):
  d=np.array([np.cos(th),np.sin(th)]);v=B-A;de=d[0]*v[:,1]-d[1]*v[:,0];good=abs(de)>1e-12;r=np.divide(A[:,0]*v[:,1]-A[:,1]*v[:,0],de,out=np.zeros_like(de),where=good);t=np.divide(A[:,0]*d[1]-A[:,1]*d[0],de,out=np.zeros_like(de),where=good);counts.append(int((good&(r>0)&(t>=0)&(t<1)).sum()))
 return {'y':float(y),'segments':len(a),'uniqueSectionNodes':len(uu),'actualRawSectionConnectedComponents':int(cc),'allSectionNodeDegree2':bool(np.all(deg==2)),'actual72NeutralRaysSingleCrossing':bool(min(counts)==max(counts)==1),'sectionCenterXZ':c.tolist(),'sectionHalfWidthXZ':((hi-lo)/2).tolist(),'sectionLoXZ':lo.tolist(),'sectionHiXZ':hi.tolist()}
def row_ids():
 c=cam(0);q=np.c_[np.zeros(len(STATIONS)),STATIONS,np.full(len(STATIONS),CENTER[2])];return np.rint(c(q)[:,1]-.5).astype(int)
def observe(masks):
 ids=row_ids();eff=CENTER[1]+(N/2-(ids+.5))*SPAN/N;C=[];W=[];boundary=[]
 # front screen right positive X, profile screen right negative Z. Same actual calibrated row centers.
 for y,a in zip(TRAIN,masks):
  assert a.shape==(N,N)
  bb=[]
  for j in ids:
   x=np.flatnonzero(a[j]);assert len(x)>5 and x[0]>0 and x[-1]<N-1 and np.all(np.diff(x)==1),'Disconnected or clipped observed neck section support'
   mn,mx=(np.asarray([x[0],x[-1]+1])-N/2)*SPAN/N
   b=np.asarray([CENTER[0]+mn,CENTER[0]+mx])if y==0 else np.asarray([CENTER[2]-mx,CENTER[2]-mn])
   bb.append(b.tolist())
  b=np.asarray(bb);C.append(np.mean(b,axis=1));W.append(np.diff(b,axis=1).ravel()/2);boundary.append(bb)
 return {'physicalStationY':eff.tolist(),'stationRows':ids.tolist(),'centerXZ':np.asarray(C).T.tolist(),'halfWidthXZ':np.asarray(W).T.tolist(),'actualObservedBoundsByYaw':boundary,'physicalPixelMM':SPAN/N*1000}
def qualification(n,t):
 a,b=np.asarray(n['centerXZ']),np.asarray(t['centerXZ']);h,j=np.asarray(n['halfWidthXZ']),np.asarray(t['halfWidthXZ']);ratio=j/h;d=b-a
 width=np.abs(2*(j-h))*1000;cc=np.abs(d)*1000
 changed=(np.maximum(width.max(1),cc.max(1))>=.5)
 return {'sourceObservedChangedStations':int(changed.sum()),'maxActualWidthDeltaMM':float(width.max()),'maxActualCenterDeltaMM':float(cc.max()),'minScaleRatio':float(ratio.min()),'maxScaleRatio':float(ratio.max()),'eligible':bool(changed.sum()>=2 and ratio.min()>=.75 and ratio.max()<=1.25 and np.max(np.abs(d))<=.01)}
