"""Repeat-view reality check with ZERO accumulated track steps (f0->235 direct).
Not used to select calibration. Unknown generated source appearance changes
are explicit; no claim precise same yaw. Fit a common 2D rigid/one-small-yaw
image motion only using prior camera-marker set, evaluate independent marks.
"""
import os
from pathlib import Path
import json,sys
from PIL import Image,ImageDraw
import numpy as np
from scipy.optimize import least_squares
from scipy.interpolate import CubicSpline
D=Path(__file__).resolve().parent;S=Path(os.environ['ANIMAKER_Q1_INPUT_DIR']);import cv2;cv2.setNumThreads(1)
T=json.load(open(D/'actual-semantic-tracks.json'))['tracks'];P=json.load(open(S/'bare-frame-poses.json'))['frames'];q=json.load(open(D/'actual-calibration-receipt.json'));fit=q['models']['smoothYaw']
ims=[Image.open(S/'frames'/f'{f:03d}.jpg').convert('RGB') for f in (0,235)];gray=[cv2.cvtColor(np.asarray(im),cv2.COLOR_RGB2GRAY) for im in ims]
tr=[t for t in T if '0'in t['points']];a=np.array([t['points']['0'][:2]for t in tr],dtype='float32')[:,None]/2
p,good,err=cv2.calcOpticalFlowPyrLK(gray[0],gray[1],a,None,winSize=(23,23),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01))
b,ok,er2=cv2.calcOpticalFlowPyrLK(gray[1],gray[0],p,None,winSize=(23,23),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01))
fb=np.linalg.norm((b-a)[:,0],axis=-1)*2
val=(good[:,0]>0)&(ok[:,0]>0)&(fb<.6)&(err[:,0]<16)&(np.linalg.norm((p-a)[:,0],axis=-1)<12)
# direct photometric local correlation verifies identifiable ink, not a flow
# landmark marched through invisible parts of rotation.
corr=[]
for x,y in zip(a[:,0],p[:,0]):
 A=cv2.getRectSubPix(gray[0],(9,9),tuple(x)).astype(float);B=cv2.getRectSubPix(gray[1],(9,9),tuple(y)).astype(float);A-=A.mean();B-=B.mean();corr.append(float(np.sum(A*B)/max(1e-12,np.linalg.norm(A)*np.linalg.norm(B))))
corr=np.array(corr);val&=corr>.78
rows=[]
for k,t in enumerate(tr):
 if not val[k]:continue
 X=np.array(fit['landmarks'][t['id']][0]);x0=a[k,0]*2;y0=p[k,0]*2
 rows.append(dict(id=t['id'],role=t['role'],region=t['region'],obs0=x0.tolist(),obs235=y0.tolist(),fbPx=float(fb[k]),directPatchCorrelation=float(corr[k]),xyz=X.tolist()))
# old 0 vs estimated closure yaw only, no invented physical pose.
prev=float(P[235]['yaw']);current=prev+fit['yawDeltaByFrame'][235]
def ry(P,yaw):
 a=np.radians(yaw);x,y,z=P.T;return np.c_[x*np.cos(a)-z*np.sin(a),y]
p0=np.array([r['obs0']for r in rows]);p1=np.array([r['obs235']for r in rows]);X=np.array([r['xyz']for r in rows]);cam=np.array([r['role']=='camera'for r in rows]);mid=np.array([360.,500.])
def predict(q):
 # Additional small yaw, image roll and global translation; no scale/free shape.
 y=current+q[0];delta=ry(X,y)-ry(X,0);a=np.radians(q[1]);R=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]]);return (p0+delta-mid)@R.T+mid+q[2:]
assert cam.sum()>=4
f=least_squares(lambda z:np.r_[((predict(z)-p1)[cam]).ravel(),z/[3,2,4,4]],np.zeros(4),bounds=([-4,-3,-6,-6],[4,3,6,6]),loss='soft_l1',f_scale=2.)
old=p0+(ry(X,prev)-ry(X,0));new=predict(np.zeros(4));best=predict(f.x)
def stat(p,m):
 d=np.linalg.norm(p[m]-p1[m],axis=1)
 return dict(n=len(d),mean=float(d.mean()),median=float(np.median(d)),p90=float(np.quantile(d,.9)),max=float(d.max()))
r=dict(note='Direct repeat-view actual image feature tracking f0->235; no previous frame stepping. Actual old closure yaw1.8deg, not exact identical pose; compare actual predicted yaw motion and a bounded global adjustment fitted only prior camera markers. Remnant includes generated appearance/shape and direct marker identification noise; no physical depth calibration truth.',sourceYawBefore=float(prev),candidateYaw=float(current),additionalPose=f.x.tolist(),sourceDirectMarkerCount=len(rows),fbP90=float(np.quantile([x['fbPx']for x in rows],.9)),corrMedian=float(np.median([x['directPatchCorrelation']for x in rows])),results={nm:{'prior':stat(old,m),'globalYaw':stat(new,m),'commonRigidAdjustment':stat(best,m)}for nm,m in [('camera',cam),('independent',~cam)]},regions={})
for rgn in sorted({r['region']for r in rows}):
 m=(~cam)&np.array([r['region']==rgn for r in rows])
 if m.any():r['regions'][rgn]={'prior':stat(old,m),'globalYaw':stat(new,m),'commonRigidAdjustment':stat(best,m)}
r['markers']=rows;(D/'closure-direct-receipt.json').write_text(json.dumps(r,indent=1));print(json.dumps({k:v for k,v in r.items()if k!='markers'},indent=1))
# show true repeat source, actual source point vs prediction after common rigid alignment.
w,h=320,350;board=Image.new('RGB',(w*2,h+34),'#223240');d=ImageDraw.Draw(board);d.text((5,4),'DIRECT ACTUAL NEUTRAL REPEAT / ZERO FLOW CHAIN / FIXED SHAPE TEST',fill='white')
for j,im in enumerate(ims):
 a=im.copy();dr=ImageDraw.Draw(a)
 for i,x in enumerate(rows):
  v=np.array(x['obs0']if j==0 else x['obs235'])/2;c='#1665ce' if cam[i] else '#ffa52e';dr.ellipse([v[0]-1.5,v[1]-1.5,v[0]+1.5,v[1]+1.5],fill=c)
  if j==1:
   b0=best[i]/2;dr.line([tuple(v),tuple(b0)],fill='#12c6da',width=1)
 board.paste(a.crop((35,75,325,385)).resize((w,h)),(j*w,34))
 d.text((4+j*w,18),['f000 real front','f235 nearly repeated front; cyan residual after common rigid'][j],fill='#daf0f4')
board.save(D/'actual-front-closure.jpg',quality=95)
