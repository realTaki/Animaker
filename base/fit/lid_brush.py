"""Compile sparse pencil edge observations into calibrated head-local draw units.
Fallback and mirror for missing far eyes are explicit; no new view used for fit."""
if __package__:
 from .fit import aligned,load,save
else:
 from fit import aligned,load,save
import sys,numpy as np
def compilebrush(frames,source,observed,guide,config):
 for row in frames:
  camera=row['degrees'];nominal=next(k for k,v in config['cameraYaw'].items() if v==camera)
  samples=guide.get(nominal,{})
  for eye in ('near','far'):
   pts=samples.get(eye)
   if pts is None:continue
   points={e+str(i):p for e,seq in pts.items() for i,p in enumerate(seq)};angle=source[str(camera)];target=observed[nominal];mapped=aligned(angle,{'crown':target['crown'],'chin':target['chin'],**points})
   for side in ('Top','Bottom'):
    h=np.array([(config['jointPixel'][1]-mapped[side+str(i)][1])*config['mmPerPixel'] for i in range(8)])
    # Tie soft-taper ends together. Nasal/pupil transition remains continuous;
    # they are places where the thick central stroke ends in a pointed lash.
    row[eye]['brush'+side+'A']=np.round(h[:4],3).tolist();row[eye]['brush'+side+'B']=np.round(h[4:],3).tolist()
 if config.get('bilateral',False):
  row=frames[0]
  for k in ['brush'+s+t for s in ('Top','Bottom') for t in 'AB']:
   if k in row['near'] and k in row['far']:
    v=np.round((np.array(row['near'][k])+row['far'][k])*.5,4).tolist();row['near'][k]=list(v);row['far'][k]=list(v)
 return frames
if __name__=='__main__':save(sys.argv[6],compilebrush(*[load(p) for p in sys.argv[1:6]]))
