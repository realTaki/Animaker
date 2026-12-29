"""Actual source-qualified front-throat visible directional support on new wide native profile; no fit."""
from profile_base import *
from scipy.ndimage import gaussian_filter1d
T0=__import__('time').monotonic()
O0=np.asarray(O);source=pf['actualSourceGauge'];scale=source['pixelsPerM'];axis=source['axisRawX'];obs=[r for r in pf['actualAllOuterEdgeObservationRows']if r['newNeckRegionObservation']and r['split']=='fit']
# Actual observed direction only: source camera x axis. In all 8 fit rows right edge with side/oblique camera. Two compact anterior-only radial controls.
assert all(r['side']=='R'for r in obs);s=np.unique(np.r_[bu,hu,np.arange(720)/720]);L0,U,r0,r1,d,dy,dr0,dr1=params(s);theta=2*np.pi*s-np.pi;front=np.maximum(np.cos(theta),0)**2
def eval_y(y,g):
 t=(y-L0[:,1])/dy;assert np.all(t>=0)and np.all(t<=1)
 B0=16*t*t*(1-t)*(1-t);B1=B0*(2*t-1)
 r=(2*t**3-3*t**2+1)*r0+(t**3-2*t**2+t)*dy*dr0+(-2*t**3+3*t**2)*r1+(t**3-t**2)*dy*dr1+front*(g[0]*B0+g[1]*B1)
 return O0+r[:,None]*d
def predict(r,g):
 q=eval_y(r['worldYAtExactPixelCenter'],g);yaw=np.radians(r['yawDeg']);xx=q@np.array([np.cos(yaw),-np.sin(yaw)]);return axis+scale*xx.max()
x=np.zeros(2);truth=np.array([r['actualOuterEdgeX']+.5 for r in obs]);base=np.array([predict(r,x)for r in obs]);delta=.001;J=np.stack([(np.array([predict(r,x+np.eye(2)[i]*delta)for r in obs])-base)/delta/1000 for i in range(2)],1)
sv=np.linalg.svd(J,compute_uv=False);rows=[dict(frame=r['sourceFrame'],Y=r['worldYAtExactPixelCenter'],truthPixel=float(t),basePixel=float(b),pixelResidual=float(b-t),sourceVisibleOnly=True,derivPxPerMm=j.tolist())for r,t,b,j in zip(obs,truth,base,J)]
rec={'actualFitObservations':len(rows),'actualFitFrames':sorted(set(r['sourceFrame']for r in obs)),'allActualFitOnlyRightSkinContour':True,'newWideNativePriorVisibleContourMAEPx':float(abs(base-truth).mean()),'actualFrontOnlySupportJacobianSVPxPerMm':sv.tolist(),'condition':float(sv[0]/sv[-1]),'rows':rows,'scope':'Only observed right source skin-background projected support from 3 actual source frames. No hidden rear, width or internal clavicle valid. Proposed anterior radial compact modes preserve exact endpoints and first derivatives. No candidate fit, held scoring, or source-hidden target.', 'elapsedSeconds':__import__('time').monotonic()-T0};(D/'fit-precheck.json').write_text(json.dumps(rec,indent=2)+'\n');print(json.dumps(rec,indent=2))
