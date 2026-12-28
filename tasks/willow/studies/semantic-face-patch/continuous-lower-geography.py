"""Inspect real lower face/neck and ear geometry on frozen head and original source.
Actual current skin contains original carrier vertices; show only actual matching
carrier quad edges (not triangulation or invented missing aperture vertices).
Source contours are observed moving support, not homologous 3D landmarks.
"""
import os
from pathlib import Path
import numpy as np,json,hashlib
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import binary_erosion
from collections import defaultdict
D=Path(os.environ.get('ANIMAKE_WILLOW_STUDY_DIR',str(Path(__file__).resolve().parents[4]/'dist/face-semantic-study')))
S=.414/350;H,W=350,280;frames=[0,50,80,140,190,210]
stem='continuous-broad-orbit-full'
p=json.loads((D/(stem+'-mesh.json')).read_text())[:11]
old=json.loads((D/'continuous-face-features-mesh.json').read_text())[0]
b=json.loads((D/'continuous-base-local-c1-mesh.json').read_text())[0]
cams=json.loads((D/'continuous-base-source-observations.json').read_text())['camera']
P0=np.asarray(b['P'],np.float32);Pold=np.asarray(old['P'],np.float32);P=np.asarray(p[0]['P'],np.float32)
mp={tuple(q):j for j,q in enumerate(Pold)}
idx=np.array([mp.get(tuple(q),-1)for q in P0]);exists=idx>=0
PC=np.zeros_like(P0);PC[exists]=P[idx[exists]]
E=sorted({tuple(sorted((int(i),int(j))))for f in b['faces']for i,j in zip(f,np.roll(f,-1))if exists[i]and exists[j]})
# Actual matched physical skin only. Curves shown only in those facets of
# original quad graph that are not cut away or occluded by physical pieces.
def project(P,f):
 a=np.deg2rad(cams[str(f)]['yaw']);rt=np.array([np.cos(a),0,-np.sin(a)]);to=np.array([np.sin(a),0,np.cos(a)])
 return np.c_[140+cams[str(f)]['shiftX']+P@rt/S,175-(P[:,1]-1.615)/S],P@to
def raster(f):
 dep=np.full((H,W),-np.inf);owner=np.full((H,W),-1)
 for j,r in enumerate(p):
  V=np.asarray(r['P'],np.float32).astype(float);F=np.asarray(r['F'],int);X,Z=project(V,f)
  for tr in F:
   t=X[tr];M=np.c_[t[1]-t[0],t[2]-t[0]]
   if np.linalg.det(M)>=-1e-7:continue
   x0=max(0,int(np.floor(t[:,0].min()-.5)));x1=min(W,int(np.ceil(t[:,0].max()+.5)));y0=max(0,int(np.floor(t[:,1].min()-.5)));y1=min(H,int(np.ceil(t[:,1].max()+.5)))
   if x1<=x0 or y1<=y0:continue
   yy,xx=np.mgrid[y0:y1,x0:x1];q=(np.c_[xx.ravel()+.5,yy.ravel()+.5]-t[0])@np.linalg.inv(M).T;ww=np.c_[1-q.sum(1),q];zz=ww@Z[tr]
   go=(ww.min(1)>=-1e-7)&(zz>dep[yy.ravel(),xx.ravel()]);Y=yy.ravel()[go];X1=xx.ravel()[go];dep[Y,X1]=zz[go];owner[Y,X1]=j
 return dep,owner
def edge(m):return m&~binary_erosion(m)
def ext(m,y):
 x=np.flatnonzero(m[y]);return None if not len(x)else [int(x.min()),int(x.max())]
def smooth_lines(im,xy,z,dep,owner):
 dr=ImageDraw.Draw(im)
 for i,j in E:
  if min(xy[i,1],xy[j,1])>329 or max(xy[i,1],xy[j,1])<190:continue
  # Independent continuous edge samples, compare pixel-center body depth at
  # closest sample pixel. 1px support tolerance accommodates coarse slope.
  prev=None
  col=(13,128,184) if b['labels'][i].split('.')[-1]==b['labels'][j].split('.')[-1] else (62,162,110)
  for u in np.linspace(0,1,max(4,int(np.linalg.norm(xy[i]-xy[j])*2))):
   q=(1-u)*xy[i]+u*xy[j];d=(1-u)*z[i]+u*z[j];xx,yy=np.floor(q).astype(int)
   v=0<=xx<W and 0<=yy<H and owner[yy,xx]==0 and d>=dep[yy,xx]-.0014
   if v:
    if prev is not None:dr.line([tuple(prev),tuple(q)],fill=col,width=1)
    prev=q
   else:prev=None
# Direct manual source profile landmarks, historical images; view-specific
# contour extrema even on nose/neck, not exact fixed control correspondences.
# This is a visible outline annotation used to localize repair, no fit yet.
source_marks={
 0:{'chin bottom':(140,290),'jaw lower turn R':(174,276),'jaw lower turn L':(106,276),'neck attachment R':(171,279),'neck attachment L':(82,279)},
 50:{'chin floor':(80,289),'jaw slope end':(155,255),'anterior neck join':(111,282),'posterior neck turn':(183,282)},
 80:{'nose tip':(26,214),'upper lip':(39,246),'lower lip notch':(42,253),'chin floor':(62,286),'submandibular notch':(113,281),'occiput-neck turn':(182,278)},
 140:{'posterior nape left':(79,270),'posterior nape right':(153,268),'occiput-jaw left':(55,260),'occiput-jaw right':(181,249)},
 190:{'nose tip':(261,216),'upper lip':(246,246),'lower lip notch':(245,252),'chin floor':(219,284),'submandibular notch':(176,281),'occiput-neck turn':(102,278)},
 210:{'chin floor':(197,287),'jaw slope end':(118,260),'anterior neck join':(151,283),'posterior neck turn':(76,278)}}
# Use the actual selected mask edge nearest hand landmark only for confirmed visible contour.
# Some user source images are approximate non-rigid generated viewpoints.
R={};imgs=[];clay=Image.open(D/(stem+'-actual.png')).convert('RGB')
for n,f in enumerate(frames):
 dep,own=raster(f);src=Image.open(D/f'source-bare-{f}.jpg').resize((W,H)).convert('RGB');sm=np.asarray(Image.open(D/f'base-source-mask-f{f}.png'))>128;m=own>=0
 a=np.asarray(src).copy();a[edge(sm)]=[235,75,140];a[edge(m)]=[0,185,249]
 ov=Image.fromarray(a);xy,z=project(PC,f);smooth_lines(ov,xy,z,dep,own)
 dr=ImageDraw.Draw(ov)
 for k,q in source_marks[f].items():
  x,y=q;dr.ellipse((x-2,y-2,x+2,y+2),fill=(255,190,32))
 # Quantify per scanline *visible support*, no claim every extremum fixed point.
 rows=[]
 for y in range(205,331):
  a0,a1=ext(sm,y),ext(m,y)
  if a0 and a1:rows.append({'y':y,'source':a0,'actual':a1,'error':(np.array(a1)-a0).tolist()})
 region={}
 for name,lo,hi in [('noseMouth',205,245),('jaw',245,282),('neck',292,328)]:
  rr=[r for r in rows if lo<=r['y']<=hi]
  if rr:
   arr=np.array([r['error']for r in rr]);region[name]={'rows':len(arr),'absEdgeMAE':float(abs(arr).mean()),'signedLRmean':arr.mean(0).tolist(),'maxAbs':int(abs(arr).max())}
 R[f]={'camera':cams[str(f)],'manualSourceDisplayLandmarks':source_marks[f],'regions':region,'scanlineEdges':rows}
 imgs.append((src,ov,clay.crop((n*280,1050,(n+1)*280,1400))))
# Locate actual geometric angle discontinuity on original matching carrier
# from triangles whose active original coords all match actual physical skin.
F=np.asarray(b['F'],int);known=np.all(exists[F],axis=1);N=np.zeros((len(F),3))
q=PC[F[known]].astype(float);nv=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]);N[known]=nv/np.linalg.norm(nv,axis=1)[:,None]
ed=defaultdict(list)
for i,f in enumerate(F):
 for a,c in zip(f,np.roll(f,-1)):ed[tuple(sorted((int(a),int(c))))].append(i)
lower=[]
for pair,t in ed.items():
 if len(t)!=2 or not np.all(known[t]):continue
 q=PC[list(pair)].mean(0);y=175-(q[1]-1.615)/S
 if y<230 or y>330:continue
 ang=float(np.degrees(np.arccos(np.clip(N[t[0]]@N[t[1]],-1,1))))
 lower.append({'edge':list(pair),'labels':[b['labels'][i]for i in pair],'centerPxEquivalent':[float(q[0]/S),float(y),float(q[2]/S)],'physicalDihedralDeg':ang})
lower.sort(key=lambda r:-r['physicalDihedralDeg'])
# Actual screenshot clay row reused if capture dimensions match the renderer;
# source/photo row and true wire overlay at natural same registration scale.
ww=210;hh=263;pad=28;out=Image.new('RGB',(len(frames)*ww,3*(hh+pad)+116+pad),(25,32,46));dr=ImageDraw.Draw(out)
font=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf',16)
for j,t in enumerate(['Actual historical source | approximate frozen cameras','Actual source overlay: source outline magenta; physical silhouette cyan; true carrier meridians blue / bands green','Current ordinary physical clay | same camera (already captured)']):
 dr.text((8,j*(hh+pad)+5),t,font=font,fill='white')
for j,(s,o,c) in enumerate(imgs):
 for row,im in enumerate([s,o,c]):out.paste(im.resize((ww,hh)),(j*ww,row*(hh+pad)+pad))
 # Zoom lower anatomy source/true model wire, still source backdrop.
 cr=o.crop((20,205,260,335));out.paste(cr.resize((ww,114)),(j*ww,3*(hh+pad)+pad))
dr.text((8,3*(hh+pad)+5),'Lower contour and source-only landmark cues (yellow); neck cutoff/shoulder excluded after y328',font=font,fill='white')
out.save(D/'continuous-lower-geography-board.jpg',quality=94)
sha=lambda q:hashlib.sha256(q.read_bytes()).hexdigest()
z={'scope':'Actual carrier and true source support diagnostic; not a fit, no exact 3D source point correspondence. Historical approximate cameras. Source mask moving boundary; low wire actual matched original surface, omitted cut/occluded points. Manual cues approximate. True source neck shoulder excluded after y328.',
'actualGlbSha256':sha(D/(stem+'.glb')),'originalCarrierV':len(P0),'actualMatchedCarrierV':int(exists.sum()),'actualMatchedCarrierEdges':len(E),'lowerPhysicalEdges':len(lower),'lowerDihedralP95':float(np.quantile([a['physicalDihedralDeg']for a in lower],.95)),'worst30LowerEdges':lower[:30],
'views':R,'boardSha256':sha(D/'continuous-lower-geography-board.jpg')}
(D/'continuous-lower-geography.json').write_text(json.dumps(z,indent=2)+'\n')
print('clay dimensions',clay.size,'board',z['boardSha256'],'carrier',int(exists.sum()),len(E),'lower',z['lowerDihedralP95'])
for f,r in R.items():print(f,r['regions'])
for a in lower[:12]:print(a)
