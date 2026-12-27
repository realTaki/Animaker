"""Convert separate, matched upper-ink outline + aperture rails to canthus space.
No images are needed at runtime. x=0 is the nasal canthus, x=1 temporal;
y=0..1 covers the measured lower and upper extrema. One physical scale for
the entire ink and aperture avoids thickening the profile when its upper rail is flat. Identical outline landmark order supports a turn."""
import sys,json
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator
def make(d):
 a,b=np.array(d['corners'],float);span=b[0]-a[0];up=np.array(d['upper']);lo=np.array(d['lower'])
 hu=np.mean([a[1],b[1]])-up[:,1].min();hl=lo[:,1].max()-np.mean([a[1],b[1]])
 if min(span,hu,hl)<=0:raise ValueError('Expected nasal→temporal x and positive aperture height')
 yBottom=lo[:,1].max();height=yBottom-up[:,1].min()
 def norm(v,g):
  z=np.array(v,float);t=(z[:,0]-a[0])/span;return np.stack([t,(yBottom-z[:,1])/height],1)
 out={}
 for k in ['upper','lower','crease']:
  z=norm(d[k],hl if k=='lower' else hu);xs=np.linspace(0,1,19);out[k]=np.round(np.stack([xs,PchipInterpolator(z[:,0],z[:,1],extrapolate=False)(xs.clip(z[0,0],z[-1,0]))],1),4).tolist()
 out['ink']=np.round(norm(d['ink'],hu),4).tolist();return out
if __name__=='__main__':
 src=json.loads(Path(sys.argv[1]).read_text());out={k:make(f) for k,f in src.items()}
 if len(out['front']['ink'])!=len(out['profile']['ink']):raise ValueError('Corresponding outer contour landmarks required')
 Path(sys.argv[2]).write_text(json.dumps(out,separators=(',',':'))+'\n')
