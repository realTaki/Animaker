"""Bounded fixed 3D tip direction proxy fitted on actual visible physical
strand ID crop and raw dark source rows. Holdout is never optimized. The
image warp here only estimates an object-space direction, never the output.
The final real mesh is independently contact-audited and rendered.
"""
import argparse,json,numpy as np,itertools
from PIL import Image
from pathlib import Path
from scipy.ndimage import map_coordinates,binary_dilation
args=argparse.ArgumentParser(description=__doc__);args.add_argument('calibration',type=Path);args.add_argument('linear_audit',type=Path);args.add_argument('linear_view',type=Path);args.add_argument('baseline_view',type=Path);args.add_argument('out',type=Path);args=args.parse_args();a=args.linear_view;b=args.baseline_view;C=json.load(open(args.calibration));D=json.load(open(args.linear_audit/'mesh-audit-input.json'));P=np.array(D['P'][35])[:-2].reshape(-1,12,3).mean(1);rgb=np.array(json.load(open(a/'palette.json'))[35]['rgb']);roll,pitch=np.deg2rad([C['common_pose']['roll_deg'],C['common_pose']['pitch_deg']]);R=np.array([[np.cos(roll),-np.sin(roll),0],[np.sin(roll),np.cos(roll),0],[0,0,1]])@np.array([[1,0,0],[0,np.cos(pitch),-np.sin(pitch)],[0,np.sin(pitch),np.cos(pitch)]]);scale=C['common_pose']['scale']*520/1.65;Q=(P-[0,.5,0])@R.T*scale
obs=[]
def rgbfile(path):return np.array(Image.open(path).convert('RGB')).astype(int)
def dark(x):r,g,b=x.transpose(2,0,1);return (x.max(2)<155)&(x.min(2)>18)&(r-g<36)&(b-g>-17)
smooth=lambda x:np.clip(x,0,1)**2*(3-2*np.clip(x,0,1))
for v in C['fit']+C['holdout']:
 n=v['frame'];I=rgbfile(a/f'id-{n}.png');M=(I==rgb).all(2);source=dark(rgbfile(b/f'raw-{n}.png'));current=dark(rgbfile(a/f'model-{n}.png'));yt=260-Q[:,1]-v['offset'][1]*520/1.65;low=M&(np.arange(520)[:,None]>=yt[28]);yx=np.argwhere(low)
 if len(yx)<15:continue
 ymin,xmin=np.maximum(yx.min(0)-15,0);ymax,xmax=np.minimum(yx.max(0)+16,520);sl=np.s_[ymin:ymax,xmin:xmax];m=M[sl].astype(float);s=source[sl].astype(float);base=(current[sl]&~M[sl]).astype(float);rr,cc=np.indices(m.shape,dtype=float);w=smooth((rr+ymin-yt[28])/(yt[36]-yt[28]));area=binary_dilation(low[sl],iterations=10);ang=np.deg2rad(v['yaw_deg']);A=scale*np.stack([np.array([np.cos(ang),0,-np.sin(ang)])@R, -R[1,:]])
 obs.append((v,m,s,base,rr,cc,w,area,A,int(low.sum())))
def score(d,split,full=False):
 losses=[]
 for v,m,s,base,rr,cc,w,area,A,n in obs:
  if v['split']!=split:continue
  dx,dy=A@d;warp=map_coordinates(m,[rr-dy*w,cc-dx*w],order=1,mode='constant',cval=0);pred=np.maximum(base,warp);loss=float(np.sum(np.abs(pred-s)*area));losses.append({'frame':v['frame'],'loss':loss,'dxdy':[float(dx),float(dy)],'low_actual_ID_pixels':n})
 return losses if full else sum(q['loss']for q in losses)
z=np.zeros(3);grid=np.arange(-.03,.0301,.01);best=(score(z,'fit'),z)
for x in itertools.product(grid,repeat=3):
 d=np.array(x);val=score(d,'fit')+180*np.linalg.norm(d)
 if val<best[0]:best=(val,d)
d0=best[1].copy()
for x in itertools.product(np.arange(-.006,.0061,.003),repeat=3):
 d=d0+np.array(x)
 if np.linalg.norm(d)>.045:continue
 val=score(d,'fit')+180*np.linalg.norm(d)
 if val<best[0]:best=(val,d)
d=best[1];out={'scope':'actual candidate strand ID lower visible section, inverse image-warp proxy only; true model will deform fixed section centers, not apply image warp. Fit6 only; read held independently. Source-dark includes other dark contours','direction_H':d.tolist(),'fit_before':score(z,'fit'),'fit_after':score(d,'fit'),'holdout_before':score(z,'holdout'),'holdout_after':score(d,'holdout'),'perframe':[{'split':sp,'before':score(z,sp,True),'after':score(d,sp,True)}for sp in ['fit','holdout']]};args.out.write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
