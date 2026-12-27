"""Compile reference photographs of the open eyes into six scalar/point handles
per part. No RGB, pixel mask or source image is embedded in the model."""
import sys,json
if __package__:
 from .fit import aligned,load,save
else:
 from fit import aligned,load,save
import numpy as np
def compile(render,target,cfg):
 scale=cfg['mmPerPixel'];origin=cfg['jointPixel']
 rows=[]
 for a in cfg['fitYaw']:
  camera=cfg.get('cameraYaw',{}).get(str(a),a);p=aligned(render[str(camera)],target[str(a)])
  def metric(v):return ((np.asarray(v)-origin)*[scale,-scale]).round(3)
  row={'degrees':camera}
  for who in ('near','far'):
   if who+'Iris' not in p:continue
   l=metric(p[who+'ApertureL']);r=metric(p[who+'ApertureR'])
   u=metric(p[who+'ApertureTop']);b=metric(p[who+'ApertureLow']);ir=metric(p[who+'Iris'])
   # Segmentation sees the brighter, lower part of the iris. Use its measured
   # saturated width but locate the full iris between the upper and lower lids.
   style=cfg.get('irisTangency',{}); slant=np.deg2rad(camera); tangency=np.sin(slant)**1.65
   rx=abs(metric(p[who+'IrisR'])[0]-metric(p[who+'IrisL'])[0])*.50+style.get('limbusPaddingMm',.95)
   height=u[1]-b[1]
   # The blue pixels measure the *visible* lower pigment, not the iris diameter.
   # At tangency only part of an elliptical iris can be visible inside the lid.
   # Retain enough pigment on its temporal side and leave a scleral wedge.
   aspect=(1-tangency)*style.get('minAspectAtFront',.55)+tangency*style.get('minAspectAtProfile',.16)
   rx=max(rx,height*aspect)
   ir[0]=max(ir[0],l[0]+rx*.72)
   centerY=(u[1]+b[1])*.5+style.get('upperLidOverlap',.15)*height
   if who=='near':
    # Measured pigment at grazing angle approaches the nasal limbus.
    ir[0]=max(ir[0],l[0]+rx*(.72+.35*tangency))
    r[0]+=height*style.get('temporalInkInset',.03)
    # Grazing-angle pigment narrows but cannot vanish. The nasal eye opening,
    # cheek and lids remain intact. The frontal color calibration is unchanged.
    end=np.clip((camera-style.get('profileStart',65))/(90-style.get('profileStart',65)),0,1);end=end*end*(3-2*end)
    rx*=1-end*(1-style.get('profileWidthScale',.53))
    ir[0]-=height*.08*end
   elif who=='far':
    lo,hi=style.get('farGrazingThreshold',[23,52]);blend=np.clip((camera-lo)/(hi-lo),0,1);blend*=blend*(3-2*blend)
    rx*=1.-blend*(1.-style.get('farWidthFactor',1.))
    l[0]-=height*style.get('temporalInkInset',.03)+blend*style.get('farScleraMarginMm',0.)
    r[0]+=blend*style.get('farScleraMarginMm',0.)*.53
    ir[0]=metric(p[who+'Iris'])[0]+blend*.35
   bands={k:[float(metric(p[who+k+str(j)])[1]) for j in range(4)] for k in ['upper','lower'] if all(who+k+str(j) in p for j in range(4))}
   # Dark irises occupy the middle of the sclera mask. Their outline is not
   # the upper eyelid! Reconstruct the constrained, smooth envelope of the
   # open eye; never trace those pigment notches into an anatomical lid.
   xs=[0.,.18,.38,.62,.82,1.]
   def envelope(values,up):
    y=np.array([l[1],*values,r[1]])*(1 if up else -1)
    hull=[]
    for j in range(6):
     hull.append(j)
     while len(hull)>=3:
      A,B,C=hull[-3:]
      if (y[B]-y[A])/(xs[B]-xs[A]) >= (y[C]-y[B])/(xs[C]-xs[B]):break
      hull.pop(-2)
    return np.interp(xs,xp=np.array(xs)[hull],fp=y[hull])*(1 if up else -1)
   for k,ap,up in [('upper',u,True),('lower',b,False)]:
    if k not in bands or not cfg.get('convexLids',True):continue
    env=envelope(bands[k],up)
    peak=float(np.clip((ap[0]-l[0])/(r[0]-l[0]),.32,.69))
    peak=.65*peak+.35*.54 if up else peak
    high=max(ap[1]+height*.085,max(env)) if up else min(ap[1],min(env))
    vals=[]
    for j,t in enumerate(xs[1:-1],1):
     h=t/peak if t<peak else (1-t)/(1-peak)
     base=l[1] if t<peak else r[1]
     drawing=base+(high-base)*h*(2-h)
     vals.append(round(float(.82*drawing+.18*env[j]),4))
    bands[k]=vals
   row[who]={**bands,'ends':[*l,*r],'rim':[u[0],u[1],b[0],b[1]],'iris':[ir[0],centerY,round(rx,3),round(height*(.59+style.get('upperLidOverlap',.15)*.62+style.get('frontalVerticalCropGain',0.)*(1-tangency)),3)]}
  if 'far' not in row:
   # Follow the receding temple behind the cranial outline rather than drawing
   # a control that switches visibility at the nominal limit.
   last=rows[-1]['far'];dx=-10 if a<75 else -24
   row['far']={k:[int(v[0]*100)/100+dx,v[1],v[2]+(0 if k=='iris' else dx),v[3]] for k,v in last.items() if k not in ('upper','lower')}
   for k in ('upper','lower'):
    if k in last:row['far'][k]=last[k][:]
  rows.append(row)
 # This profile is a symmetric face. At frontal the mirrored controls must
 # coincide exactly, or the pose can pop on crossing from -0.01 to +0.01.
 if cfg.get("bilateral",True) and rows[0]['degrees']==0:
  f=rows[0];N=f['near'];F=f['far']
  def mirror(o):return {**{k:list(reversed(o[k])) for k in ('upper','lower') if k in o},'ends':[-o['ends'][2],o['ends'][3],-o['ends'][0],o['ends'][1]],'rim':[-o['rim'][0],o['rim'][1],-o['rim'][2],o['rim'][3]],'iris':[-o['iris'][0],*o['iris'][1:]]}
  fm=mirror(F);f['near']={k:np.round((np.array(N[k])+fm[k])*.5,4).tolist() for k in N};f['far']=mirror(f['near'])
 return rows
if __name__=='__main__':save(sys.argv[4],compile(load(sys.argv[1]),load(sys.argv[2]),load(sys.argv[3])))
