"""Convert sparse measured cubic landmarks/brush widths to a head-local rig.
A mirror-neutral pose is completed from actual signed head coordinates in the viewer.
"""
import numpy as np,json,sys
from pathlib import Path
def compile_strokes(pens,basis,cfg,brows=None):
 result=[]
 for k in cfg['fitYaw']:
  a=cfg['cameraYaw'][str(k)];o=basis[str(a)];k0=(o['chin'][1]-o['crown'][1])/300;mm=cfg['mmPerPixel'];s=k0*mm
  def location(v):return [*np.round((np.array(o['crown'])-cfg['jointPixel']+(np.array(v[:2])-[170,12])*k0)*[mm,-mm],3),round(v[2]*s,3)]
  observed=[np.array(c,dtype=float).copy() for c in pens[str(k)]]
  # If the fringing hides brows, the separate bare design may inform the nib
  # but must not replace anchor positions observed in the clothed design.
  if brows:
   for i,eye in enumerate(('near','far'),1):
    info=brows[str(k)].get(eye);c=observed[i]
    if info and np.max(c[:,2])>.1:
     span=abs(c[-1,0]-c[0,0]);centre=np.dot([.125,.375,.375,.125],c[:,1])
     c[:,1]=.50*c[:,1]+.50*(centre+np.array(info['y'])*span)
     radii=np.array(info['radius'])*span
     c[:,2]=c[:,2]*.20+.80*np.clip(radii,.12,3.6)
  result.append(dict(yaw=a,curves=[[location(v) for v in c] for c in observed]))
 return result
if __name__=='__main__':
 read=lambda p:json.loads(Path(p).read_text());Path(sys.argv[4]).write_text(json.dumps(compile_strokes(*[read(p) for p in sys.argv[1:4]],brows=read(sys.argv[5]) if len(sys.argv)>5 else None),separators=(',',':'))+'\n')
