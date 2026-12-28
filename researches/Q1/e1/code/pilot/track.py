import os
from pathlib import Path
import json,csv,hashlib,sys
from PIL import Image,ImageDraw
import numpy as np
D=Path(__file__).resolve().parent;S=Path(os.environ['ANIMAKER_Q1_INPUT_DIR']);import cv2;cv2.setNumThreads(1)
pose=json.load(open(S/'bare-frame-poses.json'));R={i['frame']:i for i in pose['frames']};P=np.array([R[i]['phase']for i in range(236)]);sig=json.load(open(S/'signals.json'));sel={int(r['frame']):r for r in csv.DictReader(open(S/'bare-selected.csv'))};fit={f for f,r in sel.items() if r['role']=='train'}
ims=[np.asarray(Image.open(p).convert('RGB')) for p in sorted((S/'frames').glob('*.jpg'))];gray=[cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)for im in ims]
safe=[]
for im in ims:
 q=im.astype(float);bg=np.median(np.concatenate([q[:,:15],q[:,-15:]],axis=1),axis=1);fg=(np.max(abs(q-bg[:,None,:]),axis=2)>17).astype('uint8');fg=cv2.morphologyEx(fg,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
 num,cc,st,cent=cv2.connectedComponentsWithStats(fg);fg=(cc==1+st[1:,cv2.CC_STAT_AREA].argmax()).astype('uint8')
 fg=cv2.erode(fg,np.ones((3,3),np.uint8));safe.append(fg)
# We search NEW independently tracked points in fixed semantic image regions.
# This is not old iris-centroid or ear center measurement.
def roi_seed(k):
 r=sig[k];yaw=R[k]['yaw'];yy,xx=np.indices(gray[k].shape);y0=r['crown'];masks={}
 if abs(yaw)<98:
  pc=180-97*np.sin(np.radians(yaw))
  masks['mouth']=(abs(xx-pc)<24)&(yy>y0+209)&(yy<y0+229)
  pc=180-107*np.sin(np.radians(yaw))
  masks['nose']=(abs(xx-pc)<16)&(yy>y0+178)&(yy<y0+202)
 if abs(yaw)<78:
  b=np.zeros_like(gray[k],dtype=bool);e=b.copy()
  for n,x,y in r['irises']:
   if n<30:continue
   b|=(abs(xx-x)<31)&(yy>y-34)&(yy<y-20)
   if abs(yaw)<65:e|=(abs(xx-x)<38)&(abs(yy-y)<12)&(abs(xx-x)>13)
  masks['brow']=b;masks['eye-ink']=e
 if 22<abs(yaw)<159:
  e=np.zeros_like(gray[k],dtype=bool)
  for nm in ['earL','earR']:
   if nm not in r or r[nm][2]<7:continue
   x,y,c,md=r[nm];e|=(abs(xx-x)<12)&(abs(yy-y)<20)
  masks['ear']=e
 out={}
 for nm,b in masks.items():
  m=(b&safe[k].astype(bool)).astype('uint8')*255
  pts=cv2.goodFeaturesToTrack(gray[k],maxCorners=12,qualityLevel=.013,minDistance=3.,mask=m,blockSize=3)
  if pts is not None:out[nm]=pts
 return out
def track(k,pts):
 a=[{k:(q[0].astype(float),0.,0.)} for q in pts]
 for step in (-1,1):
  prev=pts.copy();ids=np.arange(len(pts))
  for i in range(k+step,236 if step>0 else -1,step):
   if abs(P[i]-P[k])>135:break
   q,v,e=cv2.calcOpticalFlowPyrLK(gray[i-step],gray[i],prev,None,winSize=(19,19),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,25,.012))
   if q is None:break
   back,vb,eb=cv2.calcOpticalFlowPyrLK(gray[i],gray[i-step],q,None,winSize=(19,19),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,25,.012))
   if back is None:break
   fb=np.linalg.norm((back-prev)[:,0],axis=1);d=np.linalg.norm((q-prev)[:,0],axis=1);xy=np.rint(q[:,0]).astype(int);ok=(v[:,0]>0)&(vb[:,0]>0)&(fb<.65)&(e[:,0]<18)&(d<6.5)&(xy[:,0]>=5)&(xy[:,0]<355)&(xy[:,1]>=70)&(xy[:,1]<365)
   xy[:,0]=xy[:,0].clip(0,359);xy[:,1]=xy[:,1].clip(0,639);ok&=safe[i][xy[:,1],xy[:,0]]>0
   for j in np.flatnonzero(ok):a[ids[j]][i]=(q[j,0].astype(float),float(fb[j]),float(e[j,0]))
   ids=ids[ok];prev=q[ok]
   if not len(ids):break
 return a
def observable(nm,i,xy):
 x,y=xy;r=sig[i];a=abs(R[i]['yaw']);xi,yi=np.rint(xy).astype(int)
 if xi<3 or xi>=357 or yi<3 or yi>=637:return False
 if not safe[i][yi-1:yi+2,xi-1:xi+2].all():return False
 # A physically identifiable feature, not a moving occluding contour.
 if nm in ('brow','eye-ink'):
  if a>=75:return False
  visible=[]
  for n,cx,cy in r['irises']:
   if n<22:continue
   if nm=='brow':visible.append(abs(x-cx)<34 and cy-36<y<cy-17)
   else:visible.append(abs(x-cx)<39 and abs(y-cy)<16)
  return any(visible)
 if nm in ('nose','mouth'):
  if a>=75:return False
  pc=180-(107 if nm=='nose' else 97)*np.sin(np.radians(R[i]['yaw']))
  low,hi=(175,204) if nm=='nose' else (207,232)
  return abs(x-pc)<27 and r['crown']+low<y<r['crown']+hi
 if nm=='ear':
  if not 225<y<289:return False
  ears=[r[z] for z in ('earL','earR') if z in r and r[z][2]>=7 and r[z][3]<3.5]
  if ears:return any(abs(x-cx)<18 and abs(y-cy)<23 for cx,cy,nn,dd in ears)
  # From straight front/rear the real protruding ears occupy lateral ends;
  # no marker is assigned to invisible interior ear locations.
  return (a<24 or a>155) and abs(x-180)>57
 return False
cand=[];seeds=[0,16,29,62,76,89,118,130,138,151,160,175,182,193,198,219,235]
assert all(k in fit or k==235 for k in seeds)
for k in seeds:
 for nm,ps in roi_seed(k).items():
  for jj,p in enumerate(track(k,ps)):
   p={i:v for i,v in p.items() if observable(nm,i,v[0])};
   if k not in p:continue
   f=[i for i in p if i in fit];span=float(np.ptp(P[f])) if len(f)>1 else 0
   if len(f)<5 or span<35:continue
   cand.append(dict(seed=k,region=nm,span=span,points=p,meanfb=float(np.mean([v[1]for v in p.values()])),seedXY=p[k][0].tolist(),nTrain=len(f)))
print('candidates',len(cand),flush=True)
# avoid repeated seeds for near-identical ink corners, keep longest reliable trajectory.
tracks=[]
for t in sorted(cand,key=lambda a:(-a['nTrain'],-a['span'],a['meanfb'],a['seed'])):
 duplicate=False
 for s in tracks:
  common=sorted(set(s['points'])&set(t['points'])&fit)
  if len(common)<4:continue
  dis=[np.linalg.norm(s['points'][i][0]-t['points'][i][0])for i in common]
  if np.median(dis)<3.:duplicate=True;break
 if duplicate:continue
 tracks.append(t)
# Deterministic within-region full-marker holdout. All mouth and eye ink are
# excluded from camera fit; disjoint tracking points in each retained physical
# brow/nose/ear class are split by stable ordered seed coordinates.
for nm in sorted({r['region']for r in tracks}):
 ts=sorted([t for t in tracks if t['region']==nm],key=lambda t:(t['seed'],*t['seedXY']))
 for k,t in enumerate(ts):t['role']='score' if nm in {'mouth','eye-ink'} or k%2==1 else 'camera'
for k,t in enumerate(tracks):
 t['id']=f'{t["region"]}-{k:02d}';t['points']={i:[*(2*u).tolist(),fb*2,e]for i,(u,fb,e)in t['points'].items()}
out=dict(sourcePoseSHA=hashlib.sha256((S/'bare-frame-poses.json').read_bytes()).hexdigest(),rosterSHA=hashlib.sha256((S/'bare-selected.csv').read_bytes()).hexdigest(),datasetFrameCount=len(ims),tracks=tracks)
(D/'actual-semantic-tracks.json').write_text(json.dumps(out,separators=(',',':')))
print([(nm,len([t for t in tracks if t['region']==nm]),len([t for t in tracks if t['region']==nm and t['role']=='camera']),sum(1 for t in tracks if t['region']==nm for f in t['points'] if f in sel and sel[f]['role']=='holdout'))for nm in sorted({t['region']for t in tracks})],flush=True)
# Explicit real point overlays permit manual spotting of tracking failures/drift.
fs=[0,29,46,62,89,108,118,138,151,168,182,198,208,219];board=Image.new('RGB',(7*202,2*235),'#1c3040');dr=ImageDraw.Draw(board)
for j,f in enumerate(fs):
 im=Image.fromarray(ims[f]);d=ImageDraw.Draw(im)
 for t in tracks:
  if f not in t['points']:continue
  x,y=np.array(t['points'][f][:2])/2;c='#16e0df' if t['role']=='camera' else '#ef9236';d.ellipse([x-2,y-2,x+2,y+2],fill=c)
 im=im.crop((32,75,328,365)).resize((202,198));x=j%7*202;y=j//7*235;dr.text((x+3,y+2),f'f{f:03d} {R[f]["yaw"]:+.1f} deg',fill='white');dr.text((x+3,y+15),'cyan camera / orange never fit',fill='#b6d8de');board.paste(im,(x,y+30))
board.save(D/'actual-marker-tracks.jpg',quality=93)
