"""Compile sparse per-view correspondences into a smooth, bounded rig-space offset lattice.
Only numeric landmarks are consumed. No source pixels, silhouettes or texture
are sampled at runtime. Training views are explicit; validation views are never fitted.
Inputs use pixel coordinates (y down) in an orthographic renderer and reference panels.
"""
import argparse,json,base64
from pathlib import Path
import numpy as np
from scipy import ndimage
from scipy.interpolate import RBFInterpolator
def load(p):return json.loads(Path(p).read_text())
def save(p,obj):Path(p).write_text(json.dumps(obj,separators=(',',':'))+'\n')
def aligned(p,q):
 def v(m,k):return np.array(m[k],float)
 A=v(p,'crown');B=v(q,'crown')
 s=(v(p,'chin')[1]-A[1])/(v(q,'chin')[1]-B[1])
 return {k:A+(np.array(v)-B)*s for k,v in q.items()}
def solve(render,target,spec,layer='face'):
 h,w=spec['grid'];lo,hi=map(np.asarray,spec['bounds']);xs=np.linspace(lo[0],hi[0],w);ys=np.linspace(lo[1],hi[1],h)
 X,Y=np.meshgrid(xs,ys);gx=np.stack([X,Y],-1);s=spec['mmPerPixel'];o=spec['jointPixel']
 def mm(v):return (v-np.array(o))*np.array([s,-s])
 allGrid=[]
 for ang in spec['fitYaw']:
  p=render[str(spec.get('cameraYaw',{}).get(str(ang),ang))];q=aligned(p,target[str(ang)])
  pts=[];disp=[];smoothing=[]
  for k in sorted(p.keys()&q.keys()):
   # Hair and flesh are separate meshes. Pull the fringe to its own measured
   # silhouette, never to an eye or mouth underneath it.
   if layer=='hair':
    if k.startswith('out'):strength=14
    elif k.startswith('hairline'):strength=95
    elif k.startswith('jawR'):strength=22
    elif k=='earIn':strength=20
    elif k in ('h10l','h10r','h20l','h20r','h35l','h35r','h50l','h50r'):strength=30
    else:continue
   else:
    if k.startswith('bridge'):strength=3.5 if ang>=50 else 24
    elif k.startswith('jaw'):strength=12
    elif k in ('mouth','chin','nose','nearIris','farIris','earEdge','earIn'):strength=8
    elif k.startswith(('nearAperture','farAperture')):strength=9
    else:continue
   pt=mm(np.array(p[k]));delta=mm(q[k])-pt
   if np.linalg.norm(delta)>35:continue
   for sign in ([-1,1] if ang==0 else [1]):
    pts.append(pt*np.array([sign,1]));disp.append(delta*np.array([sign,1]));smoothing.append(strength)
  # Neutral boundary protects clothing, shoulders and back. Fit a thin plate,
  # then blend into the underlying body across a broad neck band.
  for px in [lo[0],0,hi[0]]:
   for py in [lo[1],hi[1]]:pts.append([px,py]);disp.append([0.,0.]);smoothing.append(1.)
  u=RBFInterpolator(np.array(pts),np.array(disp),kernel='thin_plate_spline',smoothing=np.array(smoothing))
  F=u(gx.reshape(-1,2)).reshape(h,w,2)
  mask=np.clip((Y-lo[1])/45,0,1)*np.clip((hi[1]-Y)/22,0,1)*np.clip((X-lo[0])/28,0,1)*np.clip((hi[0]-X)/28,0,1)
  F*=mask[:,:,None]
  # Ensure the symmetric part of the map Jacobian stays positive:
  # bilinear cell gradients at their four corners bound every interior
  # point by convexity. The cone remains convex across angular blends.
  # Regularize only endangered regions instead of smearing the entire head.
  for iteration in range(120):
   dx=np.diff(F,axis=1)/(xs[1]-xs[0]);dy=np.diff(F,axis=0)/(ys[1]-ys[0])
   bound=np.ones((h-1,w-1))
   for a in (dx[:-1],dx[1:]):
    for b in (dy[:,:-1],dy[:,1:]):
     trace=a[:,:,0]+b[:,:,1];eigen=(trace-np.sqrt((a[:,:,0]-b[:,:,1])**2+(a[:,:,1]+b[:,:,0])**2))/2
     bound=np.minimum(bound,1+eigen)
   if np.min(bound)>.33:break
   unsafe=bound<.39;v=np.zeros((h,w))
   for i,j in [(0,0),(0,1),(1,0),(1,1)]:v[i:i+h-1,j:j+w-1]+=unsafe
   v=ndimage.maximum_filter(v,3).clip(0,1)[:,:,None];F+=(ndimage.gaussian_filter(F,(.84,.84,0))-F)*v
   if iteration>85:F*=.99
  if ang==0:F[:]=0. # user-approved frontal sculpt is the neutral key
  allGrid.append(F)
 data=np.clip(np.rint(np.array(allGrid)/spec['unit']+128),0,255).astype('uint8')
 return dict(grid=spec['grid'],bounds=spec['bounds'],unit=spec['unit'],angles=[spec.get('cameraYaw',{}).get(str(a),a) for a in spec['fitYaw']],rg=base64.b64encode(data.tobytes()).decode())
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('render');a.add_argument('target');a.add_argument('spec');a.add_argument('output');a.add_argument('--layer',choices=['hair','face'],default='face');v=a.parse_args();save(v.output,solve(load(v.render),load(v.target),load(v.spec),v.layer))
