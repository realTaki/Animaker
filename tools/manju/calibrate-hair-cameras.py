"""Independent calibration of the *separate* generated hair-reference
video using original visible face/iris, not current hair contour. This
clip returns along its original side: no opposite-side observations are
invented. Back observations are qualitative approximate only.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy import ndimage
p=argparse.ArgumentParser();p.add_argument('video',type=Path);p.add_argument('head',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True);sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'base/fitting'));from multiview import *
cfg={'image_width':720,'image_height':1280,'fps':24,'image_center':[359,199],'head_height_px':194,'iris_threshold':{'r_g':40,'b_g':6,'b_g_max':100,'r_b':10},'iris_roi':[225,198,500,248]}
# A pose source video rotates towards the viewer's left, then back through
# essentially the same observed side. These are bounded trajectory priors
# only, not calibrated angle labels.
trajectory=np.array([[0,0],[15,0],[30,10],[45,35],[60,63],[75,86],[90,104],[105,141],[120,170],[138,180],[150,177],[165,155],[180,112],[195,84],[210,36],[225,10],[239,0]],float)
frames=decode_local_video(a.video,720,1280)
H=json.load(open(a.head));P=np.array(H['vertices']);E=unique_edges(H['faces']);eyes=np.array([[-.169,.357,.36],[.169,.357,.36]])
priorPose={'roll_deg':5.95,'pitch_deg':2.50,'scale':1.0}
def hair_iris(im,cfg):
 # The hair reference's actual red iris blobs are 6–24px wide, 12–18px
 # tall, centered at raw y226–242. Rose lining on the same clip has a
 # false blob below y252. Do not reuse full-head bare clip thresholds.
 r,g,b=im.astype(int).transpose(2,0,1);m=(r-g>45)&(b-g>8)&(r-b>12)&(b-g<90)
 l,t,rr,bot=cfg['iris_roi'];q=np.zeros_like(m);q[t:bot,l:rr]=True;m&=q
 cc,n=ndimage.label(m);out=[]
 for i,sl in enumerate(ndimage.find_objects(cc),1):
  if sl is None:continue
  y,x=np.where(cc[sl]==i);w=sl[1].stop-sl[1].start;h=sl[0].stop-sl[0].start
  if len(x)<20 or w<3 or h<7 or w>32 or h>26:continue
  out.append({'x':float((x.mean()+sl[1].start-359)/194),'y':float((199-y.mean()-sl[0].start)/194),'area':len(x),'width':w,'height':h})
 out=sorted(out,key=lambda x:-x['area'])[:2]
 if len(out)>1 and out[1]['area']<.18*out[0]['area']:out=out[:1]
 return sorted(out,key=lambda x:x['x'])
def skinrows(im):
 ar=im.astype(int);r,g,b=ar.transpose(2,0,1);mask=(r>185)&(g>120)&(g>b+5)&(r-g>10)&(r-b>15)
 out=[]
 for y in range(244,298,5):
  q=np.flatnonzero(mask[y,210:510])+210
  if len(q)>=12:out.append(((cfg['image_center'][1]-y)/cfg['head_height_px'],(q.min()-359)/194,(q.max()-359)/194))
 return np.array(out)
# Shared scale from near-frontal frames with two stable visible irises.
positive=[]
for n in range(0,240,4):
 yaw=float(np.interp(n,trajectory[:,0],trajectory[:,1]));o=hair_iris(frames[n],cfg)
 if yaw<=20 and len(o)==2:
  z=project(physical_pose(eyes,priorPose),yaw,[0,0]);w=abs(z[1,0]-z[0,0]);positive.append((o[1]['x']-o[0]['x'])/w)
pose=dict(priorPose,scale=float(np.clip(np.median(positive),.9,1.1)));X=physical_pose(P,pose);IE=physical_pose(eyes,pose)
result=[]
for n in sorted(set(range(0,240,6))|{45,75,90,138,150,180,195,210,239}):
 prior=float(np.interp(n,trajectory[:,0],trajectory[:,1]));es=hair_iris(frames[n],cfg);o=skinrows(frames[n])
 if prior>108:
  result.append({'frame':n,'yaw_prior':prior,'reliable':False,'reason':'back/occluded face: approximate visual orientation only'});continue
 if not es or (prior<27 and len(es)!=2):
  result.append({'frame':n,'yaw_prior':prior,'reliable':False,'reason':'insufficient reliably visible iris landmarks'});continue
 if len(es)==2 and prior<57:ix=[0,1];tar=np.array([[x['x'],x['y']] for x in es])
 else:ix=[1];best=max(es,key=lambda x:x['area']);tar=np.array([[best['x'],best['y']]])
 def calc(q):
  yaw,dx,dy=q;pe=project(IE,yaw,[dx,dy])[ix];obs=(pe-tar).ravel();pp=project(X,yaw,[dx,dy]);ext=edge_extent(pp,E,o[:,0]) if len(o) else np.empty((0,2));cont=(ext[:,0]-o[:,1]) if len(o) else np.empty(0)
  # On oblique/profile, far cheek might be covered by actual hair. Only
  # anterior visible edge is a weak camera anchor; do not fit hair outline.
  if prior<25 and len(o):cont=np.r_[cont,ext[:,1]-o[:,2]]
  return obs,cont
 def fun(q):
  e,c=calc(q);return np.r_[e,c*.20,.0018*(q[0]-prior),.08*q[1],.08*q[2]]
 ylo=max(-10,prior-18);yhi=prior+18
 f=least_squares(fun,[prior,0,0],bounds=([ylo,-.10,-.10],[yhi,.10,.10]),loss='soft_l1',f_scale=.028,max_nfev=18)
 e,c=calc(f.x);err=float(np.mean(abs(e)));edge=float(np.mean(abs(c))) if len(c) else None
 ok=err<.035 and abs(f.x[0]-prior)<17.7 and (edge is None or edge<.11)
 result.append({'frame':n,'yaw_prior':prior,'yaw_deg':float(f.x[0]),'offset':f.x[1:].tolist(),'iris_error_H':err,'visible_skin_edge_error_H':edge,'visible_iris_count':len(es),'reliable':bool(ok),'reason':'accepted visible facial anchors' if ok else 'inconsistent visible source pose/refused exact yaw'})
bins={}
for r in result:
 if r['reliable']:
  k=round(r['yaw_deg']/10);bins.setdefault(k,[]).append(r)
fit=[];held=[]
for k,v in sorted(bins.items()):
 p=min(v,key=lambda r:r['iris_error_H']);(held if k%3==1 else fit).append({**p,'angle_bin':k,'split':'holdout' if k%3==1 else 'fit'})
report={'source':'hair-reference only; different from bare-head source and creator result','common_pose':pose,'config':cfg,'candidates':result,'fit':fit,'holdout':held,'coverage_bins':sorted(bins),'unobserved':'opposite-side exact reference; back exact camera unavailable from facial landmarks'}
(a.out/'hair-cameras.json').write_text(json.dumps(report,indent=2));print('shared scale',pose['scale'],'fit',[(r['frame'],round(r['yaw_deg'],1),round(r['iris_error_H']*100,2)) for r in fit],'held',[(r['frame'],round(r['yaw_deg'],1),round(r['iris_error_H']*100,2)) for r in held]);print('coverage bins',report['coverage_bins'])
