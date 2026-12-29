from pathlib import Path
import sys,json,hashlib,argparse
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import binary_closing,binary_fill_holes,label,binary_erosion,distance_transform_edt
D=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(D/'frozen-kit/base/qa'))
from posed_glb import PosedGLB
from render_views import Camera,draw
a=argparse.ArgumentParser();a.add_argument('--held',action='store_true');arg=a.parse_args()
ct=json.load(open(__import__('os').path.expandvars('${ANIMAKE_WILLOW_CURVE_WORK}/handoff/control-table.json')))
frames=ct['train']+(ct['held_tip_curve_and_mark_frames']if arg.held else [])
models={n:list(PosedGLB(D/f).parts())for n,f in [('V6b','sleeve/willow-v6b.glb'),('V7b','tip/willow-v7b.glb'),('V8','outer-order/willow-v8.glb')]}
def mask(im):
 p=np.asarray(im,dtype=np.int16)[:,:,:3];corners=np.r_[p[:6,:8].reshape(-1,3),p[:6,-8:].reshape(-1,3),p[-6:,:8].reshape(-1,3),p[-6:,-8:].reshape(-1,3)];# lower corners can contain body/hair; mode of near-gray neutral pixels
 q=np.median(corners[(corners.max(1)-corners.min(1))<=5],axis=0)
 a=np.max(np.abs(p-q),axis=2)>18;a=binary_closing(a,iterations=2);l,n=label(a);cnt=np.bincount(l.ravel());cnt[0]=0;return binary_fill_holes(l==cnt.argmax())
def edge(s):return s&~binary_erosion(s)
res=[]
for f in frames:
 v=ct['cameras'][str(f)];c=Camera(v['target_m'],v['picture_height_m'],v['yaw_deg'],v['pitch_deg'],size=(v['pixels'][1],v['pixels'][0]))
 im=Image.open(__import__('os').path.expandvars('${ANIMAKE_WILLOW_TIP_WORK}/f%d.png')%f).convert('RGB');s=mask(im)
 q=np.asarray(ct['local_terminal_guide']['observed_polyline_by_frame'][str(f)])
 lo=np.maximum(0,np.floor(q.min(0)-[60,65]).astype(int));hi=np.minimum([s.shape[1],s.shape[0]],np.ceil(q.max(0)+[60,65]).astype(int));roi=np.zeros(s.shape,bool);roi[lo[1]:hi[1],lo[0]:hi[0]]=True
 x={}
 for n,p in models.items():
  mm=draw(p,c,passes=())['mask'];a=s&roi;b=mm&roi
  e,f2=edge(a),edge(b)
  x[n]={'IoU':float((a&b).sum()/max((a|b).sum(),1)),'contour_px':float((distance_transform_edt(~f2)[e].mean()+distance_transform_edt(~e)[f2].mean())/2),'source_pixels':int(a.sum()),'actual_pixels':int(b.sum())}
 res.append({'frame':f,'role':'held'if f in ct['held_tip_curve_and_mark_frames']else'train','fixed_roi_px':[lo.tolist(),hi.tolist()],'metrics':x})
 print(f,{k:round(v['IoU'],4)for k,v in x.items()})
out={'source_contour_scope':'Fixed local whole-figure foreground mask, source only gross visible outer silhouette; not isolated S, hidden target or true anatomy.', 'results':res}
(D/'outer-order'/('source-contour-all7.json'if arg.held else'source-contour-train.json')).write_text(json.dumps(out,indent=2))
