"""Role-independent sparse image measurements, no target vertex/depth correspondences.
This fixed source study row/ROI roster belongs to the original Sick local anterior camera gauge."""
import numpy as np
FRONT_ROWS=[180,240,280,320,350,370,400,410]
PROFILE_ROWS=[80,140,200,240,280,310,325,339,350,365,380,400,410]
def mask_stats(m,min_px):
 y,x=np.nonzero(m)
 if len(x)<min_px:return None
 return {'N':len(x),'x':float(np.mean(x)),'y':float(np.mean(y)),'w':float(np.percentile(x,95)-np.percentile(x,5)),'h':float(np.percentile(y,95)-np.percentile(y,5))}
def rowstat(m,row,mode):
 vals=[]
 for y in range(max(0,row-1),min(m.shape[0],row+2)):
  x=np.flatnonzero(m[y])
  if len(x):vals.append(float(x[-1]-x[0]+1 if mode=='width'else x[0]))
 return None if not vals else float(np.median(vals))
def measure(front,profile):
 """Only actual visible, qualified pixel measurements from two observed mask sets."""
 v={}
 for row in FRONT_ROWS:v[f'outline.front.width.y{row}']=rowstat(front['outer'],row,'width')
 yy=np.nonzero(front['outer'])[0]
 v['outline.front.crownY']=None if not len(yy)else float(yy.min())
 v['outline.front.lowerY']=None if not len(yy)else float(yy.max())
 for row in PROFILE_ROWS:v[f'outline.profile.anteriorX.y{row}']=rowstat(profile['outer'],row,'front')
 # actual visible front iris/near-side iris only; no projected geometry from hidden/far eye.
 f1=mask_stats(front['iris_pos'],32);f2=mask_stats(front['iris_neg'],32)
 for name in ['eyeSeparation','eyeCenterY','irisWidth','irisHeight']:v[f'semantic.front.{name}']=None
 if f1 is not None and f2 is not None:
  v['semantic.front.eyeSeparation']=f1['x']-f2['x']
  for name,k in [('eyeCenterY','y'),('irisWidth','w'),('irisHeight','h')]:v[f'semantic.front.{name}']=(f1[k]+f2[k])/2
 b1=mask_stats(front['brow_pos'],16);b2=mask_stats(front['brow_neg'],16)
 v['semantic.front.browCenterY']=None if b1 is None or b2 is None else (b1['y']+b2['y'])/2
 n=mask_stats(front['nose'],6);v['semantic.front.noseCenterY']=None if n is None else n['y']
 m=mask_stats(front['mouth'],8);v['semantic.front.mouthCenterY']=None if m is None else m['y'];v['semantic.front.mouthWidth']=None if m is None else m['w']
 near=mask_stats(profile['iris_pos'],24)
 for name,k in [('nearIrisX','x'),('nearIrisY','y'),('nearIrisWidth','w'),('nearIrisHeight','h')]:v[f'semantic.profile.{name}']=None if near is None else near[k]
 lid=mask_stats(profile['lid_pos'],24);v['semantic.profile.nearLidY']=None if lid is None else lid['y']
 return v
