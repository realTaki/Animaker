"""Source-only native original curved ahoge topology and authored length metadata; no actual selected target shape positions."""
from pathlib import Path
import sys,json,zipfile,hashlib,collections,numpy as np
from PIL import Image,ImageDraw,ImageFont
from io import BytesIO
import os
R=Path(os.environ['ANIMAKE_Q3E47_REPO']);S=Path(os.environ['ANIMAKE_Q3E47_SRC']);sys.path[:0]=[os.environ['ANIMAKE_Q3E47_DEPS'],str(R)]
from donor_probe import FBX,text,properties,polies
from scipy.spatial.transform import Rotation
from base.qa.render_views import Camera,raster
D=Path(__file__).resolve().parent;Z=S/'private/akane_ver1.0.zip';sha=lambda x:hashlib.sha256(x).hexdigest()
with zipfile.ZipFile(Z)as z:
 raw=z.read(next(n for n in z.namelist()if n.endswith('/PC_akane.fbx')));tx=z.read(next(n for n in z.namelist()if n.endswith('/EX3_hair.png')))
f=FBX(raw);objs={int(x.props[0]):x for x in f.tree('Objects').kids if x.props and isinstance(x.props[0],int)};ch=collections.defaultdict(list)
for c in f.tree('Connections').kids:
 if c.name=='C'and len(c.props)>=3 and isinstance(c.props[1],int)and isinstance(c.props[2],int):ch[c.props[2]].append(c.props[1])
m=next(x for x in objs.values()if x.name=='Model'and text(x.props[1])=='Hair_ahoge');geo=next(objs[i]for i in ch[m.props[0]]if objs[i].name=='Geometry'and text(objs[i].props[2])=='Mesh')
p=properties(m);rot=Rotation.from_euler('xyz',p.get('Lcl Rotation',[0,0,0]),degrees=True);scale=np.array(p.get('Lcl Scaling',[1,1,1]));P=rot.apply(geo.value('Vertices').reshape(-1,3)*scale)+np.array(p.get('Lcl Translation',[0,0,0]))
F=polies(geo.value('PolygonVertexIndex'));T=np.array([[q[0],q[j],q[j+1]]for q in F for j in range(1,len(q)-1)])
e=set(tuple(sorted((int(a),int(b))))for q in F for a,b in zip(q,np.roll(q,-1)));adj=collections.defaultdict(set)
for a,b in e:adj[a].add(b);adj[b].add(a)
pol=[i for i in range(len(P))if len(adj[i])==5];assert len(pol)==2;root=min(pol,key=lambda i:P[i,1]);tip=max(pol,key=lambda i:P[i,1])
d=np.full(len(P),-1,int);d[root]=0;todo=collections.deque([root])
while todo:
 i=todo.popleft()
 for j in adj[i]:
  if d[j]==-1:d[j]=d[i]+1;todo.append(j)
rings=[np.flatnonzero(d==j)for j in range(d.max()+1)];assert [len(x)for x in rings]==[1]+[5]*9+[1]and rings[-1][0]==tip
C=np.stack([P[x].mean(0)for x in rings]);seg=np.linalg.norm(np.diff(C,axis=0),axis=1);length=float(seg.sum());chord=float(np.linalg.norm(C[-1]-C[0]));turn=[]
for a,b in zip(np.diff(C,axis=0)[:-1],np.diff(C,axis=0)[1:]):turn.append(float(np.degrees(np.arccos(np.clip(a@b/(np.linalg.norm(a)*np.linalg.norm(b)),-1,1)))))
stations=[]
for j,x in enumerate(rings):
 pts=P[x];spread=np.linalg.norm(pts-C[j],axis=1)
 stations.append({'station':j,'sourceNativeV':len(x),'sourceNativeSectionMaxRadiusMM':float(spread.max()*1000),'sourceExactRingMembershipSHA':sha(np.asarray(x,dtype='<i8').tobytes())})
meta={}
for k in ch[geo.props[0]]:
 if objs[k].name!='Deformer'or text(objs[k].props[2])!='BlendShape':continue
 for j in ch[k]:
  if objs[j].name!='Deformer'or text(objs[j].props[1])not in ('hair_ahoge_long','hair_ahoge_short'):continue
  o=next(objs[i]for i in ch[j]if objs[i].name=='Geometry');ix=o.value('Indexes')
  meta[text(objs[j].props[1])]={'sourceSparseRows':len(ix),'sourceSparseRowSHA':sha(np.asarray(ix,dtype='<i8').tobytes()),'sourceFullWeights':np.asarray(objs[j].value('FullWeights')).tolist(),'sourceRowsAll47':bool(np.array_equal(np.sort(ix),np.arange(len(P))))}
uv=geo.first('LayerElementUV');U=uv.value('UV').reshape(-1,2);UI=uv.value('UVIndex');U=U[UI if UI is not None else np.arange(sum(map(len,F)))];st=np.r_[0,np.cumsum([len(q)for q in F])[:-1]]
TU=np.array([[U[o],U[o+j],U[o+j+1]]for q,o in zip(F,st)for j in range(1,len(q)-1)]);tex=np.asarray(Image.open(BytesIO(tx)).convert('RGB'));span=.26;center=(P.min(0)+P.max(0))/2
n=480;image=Image.new('RGB',(3*n+20,n+72),'#edf1f6');draw=ImageDraw.Draw(image);font=lambda s:ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',s);draw.text((8,8),'Actual original native curved ahoge | observed original 9 five-point sections + 2 poles',font=font(20),fill='#24394c')
for ii,y in enumerate((0,45,90)):
 cam=Camera(center,span,y,0,(n,n));h,b,dep=raster(cam(P),T,cam.size,one_sided=False);ok=h>=0;im=np.full((n,n,3),240,np.uint8);u=np.einsum('ni,nij->nj',b[ok],TU[h[ok]]);x=np.clip(np.floor(u[:,0]*tex.shape[1]).astype(int),0,tex.shape[1]-1);z=np.clip(np.floor((1-u[:,1])*tex.shape[0]).astype(int),0,tex.shape[0]-1);im[ok]=tex[z,x];a=Image.fromarray(im);d0=ImageDraw.Draw(a);xy=cam(C)[:,:2]
 for a0,b0 in zip(xy[:-1],xy[1:]):d0.line((*a0.tolist(),*b0.tolist()),fill='#21bceb',width=2)
 for j,v in enumerate(xy):
  x,y0=v;d0.ellipse((x-3,y0-3,x+3,y0+3),fill='#ffdf50');d0.text((x+5,y0-8),str(j),font=font(13),fill='#19344b')
 draw.text((8+ii*n,43),f'{y:+d}° actual source neutral | native centerline',font=font(16),fill='#24394c');image.paste(a,(8+ii*n,65))
board=D/'actual-neutral-native-ring-board.jpg';image.save(board,quality=92)
q={'actualOriginalPCFBXSHA':sha(raw),'actualSourceTextureSHA':sha(tx),'sourceNativeVAndT':[len(P),len(T)],'sourceNativePolygons':dict(collections.Counter(map(len,F))),'sourceRawPolygonEdgeCount':len(e),'sourcePoles':[root,tip],'sourceNativeRingSizes':[len(x)for x in rings],'sourceActualNativeCenterlineLengthMM':length*1000,'sourceActualNeutralRootTipChordMM':chord*1000,'sourceActualArcChordRatio':length/chord,'sourceActualCenterlineTurnDegMinMedianMax':[float(min(turn)),float(np.median(turn)),float(max(turn))],'sourceActualCenterlineSegmentMM':(seg*1000).tolist(),'sourceNeutralGeometrySHA':sha(P.tobytes()),'sourceNativeTopologySHA':sha(T.tobytes()),'sourceOriginalStations':stations,'sourceSelectedActualAuthorLengthMetadata':meta,'actualSourceNeutralRingBoardSHA':sha(board.read_bytes()),'scope':'Actual original native mesh polygon graph and selected source sparse shape index metadata; no actual original target long/short Shape Vertex displacement extracted or rendered. Curve/rings from true neutral source topology (not manufactured target).'}
(D/'source-qualification.json').write_text(json.dumps(q,indent=2)+'\n');print('SHA',sha((D/'source-qualification.json').read_bytes()));print(q)
