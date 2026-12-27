"""Measure visible near-iris centroid and span in actual raw source and
actual frozen-camera renders. Fit one symmetric fixed 3D offset to model
centroid differences, plus near vertical span ratio. No camera changes or
per-view warp. The fitted proxy needs actual geometry/occlusion validation.
"""
import argparse,json,sys
from pathlib import Path
from PIL import Image
import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares
p=argparse.ArgumentParser();p.add_argument('video',type=Path);p.add_argument('calibration',type=Path);p.add_argument('render',type=Path);p.add_argument('out',type=Path);p.add_argument('--candidate',default='semantic-face-sculpt-retopo-fork');a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'base/fitting'));from multiview import decode_local_video
D=json.load(open(a.calibration));cfg=D['config'];pose=D['common_pose'];size=460;H=cfg['head_height_px'];T=size/1.75;step=1.75*H/size;cx,cy=cfg['image_center'];cy+=.235*H;left=cx-.875*H;top=cy-.875*H;roi=[round((v-(left if i%2==0 else top))/step) for i,v in enumerate(cfg['iris_roi'])]
frames=decode_local_video(a.video,360,640)
def raw(n):return Image.fromarray(frames[n]).transform((size,size),Image.Transform.AFFINE,(step/2,0,left/2,0,step/2,top/2),Image.Resampling.BICUBIC,fillcolor=(237,232,226))
def measure(im):
 a=np.array(im).astype(int);r,g,b=a.transpose(2,0,1);m=(r-g>40)&(b-g>6)&(r-b>10)&(b-g<100);l,t,rr,bot=roi;q=np.zeros_like(m);q[t:bot,l:rr]=True;m&=q;m=ndimage.binary_closing(m,iterations=1);cc,n=ndimage.label(m);out=[]
 for i,sl in enumerate(ndimage.find_objects(cc),1):
  if sl is None:continue
  yy,xx=np.where(cc[sl]==i);w=sl[1].stop-sl[1].start;h=sl[0].stop-sl[0].start
  if len(xx)<30 or w<4 or h<7:continue
  out.append([(xx.mean()+sl[1].start-230)/T,(230-yy.mean()-sl[0].start)/T,w/T,h/T,len(xx)])
 return sorted(sorted(out,key=lambda q:-q[-1])[:2],key=lambda q:q[0])
obs=[];all_rows=[]
for v in D['fit']+D['holdout']:
 n=v['frame'];yaw=(v['yaw_deg']+180)%360-180;f=a.render/f'{a.candidate}-{n}.png'
 if not f.exists() or abs(yaw)>104:continue
 src=measure(raw(n));mdl=measure(Image.open(f).convert('RGB'))
 if not src or not mdl:continue
 all_rows.append({'frame':n,'split':v['split'],'yaw':yaw,'raw':src,'model':mdl})
 if abs(yaw)<25 and len(src)==len(mdl)==2:pairs=[(-1,src[0],mdl[0]),(1,src[1],mdl[1])]
 else:
  s=1 if yaw>0 else -1;pairs=[(s,src[-1 if s>0 else 0],mdl[-1 if s>0 else 0])]
  # At roughly side/rear transition, partial iris cutoffs do not define
  # a reliable central anchor (only near-visible region kept).
  if pairs[0][1][4]<95 or pairs[0][2][4]<95:continue
 for s,u,w in pairs:obs.append({'frame':n,'split':v['split'],'yaw':yaw,'s':s,'src':u,'model':w})
fit=[v for v in obs if v['split']=='fit'];held=[v for v in obs if v['split']=='holdout'];assert len(fit)>10 and len(held)>=5
roll,pitch=np.deg2rad([pose['roll_deg'],pose['pitch_deg']]);c,s=np.cos(roll),np.sin(roll);ca,sa=np.cos(pitch),np.sin(pitch);R=np.array([[c,-s,0],[s,c,0],[0,0,1]])@np.array([[1,0,0],[0,ca,-sa],[0,sa,ca]])
def pred(v,q):
 x=np.array([v['s']*q[0],q[1],q[2]])@R.T*pose['scale'];ang=np.deg2rad(v['yaw']);return np.array([x[0]*np.cos(ang)-x[2]*np.sin(ang),x[1]])
def residual(q,vs):return np.array([pred(v,q[:3])+np.asarray(v['model'][:2])-np.asarray(v['src'][:2]) for v in vs])
fitpos=least_squares(lambda q:np.r_[residual(q,fit).ravel(),q*.5],np.zeros(3),bounds=([-0.015,-.015,-.018],[.015,.015,.018]),loss='soft_l1',f_scale=.010)
ratios=[v['src'][3]/v['model'][3] for v in fit if abs(v['yaw'])<88];scale=float(np.clip(np.median(ratios),1,1.16))
report={'offset_H':fitpos.x.tolist(),'vertical_scale':scale,'raw_fit_count':len(fit),'raw_held_count':len(held),'metric':{},'per_frame':all_rows}
for k,vs in [('fit',fit),('held',held)]:
 before=residual(np.zeros(3),vs);after=residual(fitpos.x,vs);h0=np.array([v['model'][3]-v['src'][3] for v in vs]);h1=np.array([v['model'][3]*scale-v['src'][3] for v in vs]);report['metric'][k]={'centroid_before_H':float(np.mean(abs(before))),'centroid_proxy_after_H':float(np.mean(abs(after))),'height_before_H':float(np.mean(abs(h0))),'height_proxy_after_H':float(np.mean(abs(h1)))}
(a.out/'eye-fit.json').write_text(json.dumps(report,indent=2));(a.out/'eye-sculpt-controls.json').write_text(json.dumps({'offset_H':report['offset_H'],'vertical_scale':scale},separators=(',',':')))
print(json.dumps({k:v for k,v in report.items() if k!='per_frame'},indent=2))
