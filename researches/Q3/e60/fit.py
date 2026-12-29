"""Only known ordered native root, two isolated source raster masks and their camera gauge.
No FBX reader or selected true target interior. Two nested same-topology sweep models.
"""
from pathlib import Path
import json,hashlib,time,resource,subprocess
import numpy as np
from scipy.optimize import least_squares
D=Path(__file__).resolve().parent
N=384; SPAN=.20; PIX=SPAN/N; ROW0=N/2+.06/PIX; KEY=1975
S=np.arange(.05,1,.05); hf=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
ah=lambda a:hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def wr(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def unit(v):return v/np.linalg.norm(v)
def face_index():
 f=[]
 for i in range(9):
  for j in range(7):
   a=7*i+j;b=7*i+(j+1)%7;c=a+7;d=b+7
   f.extend(((a,b,c),(b,d,c)))
 for j in range(7):f.append((63+j,63+(j+1)%7,70))
 return np.array(f,dtype=np.uint16)
F=face_index();EDGES=np.unique(np.sort(F[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0)
# 10 core controls: x/z quadratic/cubic bend in mm, axial travel mm, independent width/depth
# taper exponent and midcourse logarithmic flare, and unwrapped total linear roll in degrees.
LOW=np.array([-180,-180,-180,-180,-6,.35,-.9,.35,-.9,-50.]);HIGH=np.array([180,180,180,180,6,2.8,1.0,2.8,1.0,50.])
# A's 6 extra DOFs only: root x/y/z shift mm, independent width/depth logarithmic scale, root roll deg.
EXT_LOW=np.array([-4,-4,-4,-.18,-.18,-18.]);EXT_HIGH=-EXT_LOW
def data():
 with np.load(D/'observations'/f'{KEY}-fit-input.npz',allow_pickle=False)as z:
  x={k:z[k].copy()for k in z.files}
 assert x['rootP'].shape==(7,3)and x['masks'].shape==(2,N,N)
 x['rootLocal']=(x['rootP']-x['C'])@x['L'].T*1000;x['commonTravel']=float(x['commonTravel'])*1000
 # All recorded continuous stations correspond to nearest actual pixel rows; use actual row centers.
 ys=np.rint(ROW0-.5-S*x['commonTravel']/(PIX*1000)).astype(int)
 x['stationY']=(ROW0-(ys+.5))*PIX*1000
 ex=[];tips=[]
 for m in x['masks']:
  row=[]
  for y in ys:
   v=np.flatnonzero(m[y]);assert len(v)and np.all(np.diff(v)==1);row.append([(v.min()-N/2)*PIX*1000,(v.max()+1-N/2)*PIX*1000])
  yy=np.where(m)[0];tips.append((ROW0-yy.min())*PIX*1000)
  ex.append(row)
 x['obs']=np.array(ex);x['tipSupport']=np.array(tips)
 return x
def bounds(A):
 return (np.r_[LOW,EXT_LOW]if A else LOW.copy(),np.r_[HIGH,EXT_HIGH]if A else HIGH.copy())
def start(d):
 s=d['stationY']/d['commonTravel'];B=np.c_[s*s,s*s*s]
 # Camera 0 right=+local X; camera +90 right=-local Z. Both tip signals actual mask pixels.
 cx=d['obs'][0].mean(1);cz=-d['obs'][1].mean(1)
 ax=np.linalg.lstsq(B,cx,rcond=None)[0];az=np.linalg.lstsq(B,cz,rcond=None)[0]
 r=d['rootLocal'];rootspan=np.ptp(r[:,[0,2]],axis=0)
 prof=np.c_[np.log(1-s),4*s*(1-s)]
 p=[]
 for k,span in enumerate(rootspan):
  y=np.log(np.maximum(d['obs'][k,:,1]-d['obs'][k,:,0],.1)/span)
  p.extend(np.linalg.lstsq(prof,y,rcond=None)[0].tolist())
 a=np.r_[ax,az,0.,p,0.]
 return np.clip(a,LOW+1e-7,HIGH-1e-7)
def mesh(d,x,A,world=False):
 x=np.asarray(x);q=x[:10]; base=q[:4];tr=d['commonTravel']+q[4]
 pw,fw,pd,fd,rdeg=q[5:10];v=x[10:16]if A else np.zeros(6)
 s=np.linspace(0,1,11);h=1-3*s*s+2*s*s*s;hp=-6*s+6*s*s
 cx=base[0]*s*s+base[1]*s*s*s;cz=base[2]*s*s+base[3]*s*s*s
 C=np.c_[cx,tr*s,cz]+h[:,None]*v[:3]
 Cdot=np.c_[2*base[0]*s+3*base[1]*s*s,np.full(11,tr),2*base[2]*s+3*base[3]*s*s]+hp[:,None]*v[:3]
 # RMF minimal proper rotation from previous tangent. Width axis starts exact known (+X), section normal/back starts +Z.
 r=d['rootLocal'];W=(1-s[:10])**pw*np.exp(fw*4*s[:10]*(1-s[:10])+v[3]*h[:10])
 H=(1-s[:10])**pd*np.exp(fd*4*s[:10]*(1-s[:10])+v[4]*h[:10])
 last=np.array([0.,1.,0]);u=np.array([1.,0.,0.]);allp=[]
 for i in range(10):
  t=unit(Cdot[i]);axis=np.cross(last,t);sin=np.linalg.norm(axis);cos=last@t
  if sin>1e-12:
   a=axis/sin;u=u*cos+np.cross(a,u)*sin+a*(a@u)*(1-cos)
  u=unit(u-t*(u@t));b=np.cross(u,t);phi=np.radians(rdeg*s[i]+v[5]*h[i]);a1=np.cos(phi)*u+np.sin(phi)*b;b1=np.cross(a1,t)
  allp.append(C[i]+r[:,0,None]*W[i]*a1+r[:,2,None]*H[i]*b1+r[:,1,None]*t)
  last=t
 P=np.vstack((*allp,C[-1]))
 if not A:P[:7]=d['rootLocal']
 if world:
  out=P/1000@d['L']+d['C']
  if not A:out[:7]=d['rootP']
  return out
 return P
def supports(P,d,A):
 # Exact projected extrema of actual candidate triangle-edge intersection at measured longitudinal pixel rows.
 a=P[EDGES[:,0]];b=P[EDGES[:,1]];dy=b[:,1]-a[:,1];out=[]
 for y in d['stationY']:
  keep=(abs(dy)>1e-12)&(np.minimum(a[:,1],b[:,1])-1e-9<=y)&(np.maximum(a[:,1],b[:,1])+1e-9>=y)
  if not np.any(keep):
   # Explicit missing-support penalty continuous near longitudinal interval; never hide.
   gap=max(P[:,1].min()-y,y-P[:,1].max(),0)
   q=P[np.argmin(abs(P[:,1]-y))];out.append([q[0]-15-gap,q[0]+15+gap,-q[2]-15-gap,-q[2]+15+gap]);continue
  q=a[keep]+(b[keep]-a[keep])*((y-a[keep,1])/dy[keep])[:,None]
  out.append([q[:,0].min(),q[:,0].max(),-q[:,2].max(),-q[:,2].min()])
 return np.array(out).reshape(-1,2,2).transpose(1,0,2),np.full(2,P[:,1].max())
def run(A,d):
 init=start(d); x0=np.r_[init,np.zeros(6)]if A else init
 lo,hi=bounds(A);mid=(lo+hi)/2;scale=(hi-lo)/2
 calls=0;st=time.monotonic()
 def residual(norm):
  nonlocal calls;calls+=1
  x=mid+scale*norm;P=mesh(d,x,A);r,t=supports(P,d,A)
  # Same physical support errors in mm; root freedom only soft prior (not target truth).
  e=np.r_[(r-d['obs']).ravel(),t-d['tipSupport'], .10*(x[:10]-init)/(hi[:10]-lo[:10])]
  if A:e=np.r_[e,.25*x[10:13],.25*x[13:15]/.18,.25*x[15]/18.]
  return e
 r=least_squares(residual,(x0-mid)/scale,bounds=(-np.ones(len(x0)),np.ones(len(x0))),method='trf',ftol=1e-7,xtol=1e-7,gtol=1e-7,max_nfev=50,x_scale='jac')
 x=mid+scale*r.x;P=mesh(d,x,A,world=True);Q=mesh(d,x,A)
 obs,tip=supports(Q,d,A);err=np.r_[(obs-d['obs']).ravel(),tip-d['tipSupport']]
 assert calls<=850
 return P,dict(shapeControls=x.tolist(),sourceInit=x0.tolist(),optimizerStatus=int(r.status),converged=bool(r.success),reportedNFEV=int(r.nfev),actualForwardCalls=calls,elapsedS=time.monotonic()-st,trainMAE_mm=float(abs(err).mean()),trainRMSE_mm=float(np.sqrt(np.mean(err**2))),trainMaxAbs_mm=float(abs(err).max()),onBounds=np.flatnonzero(abs(r.x)>.9999).tolist(),trainSupport=obs.tolist(),trainTip=tip.tolist())
def main():
 subprocess.run(['sha256sum','-c','protocol.sha256'],cwd=D,check=True);d=data();o=D/'candidate';o.mkdir(exist_ok=False)
 stats={};Pall=[]
 for a in ('A','B'):
  P,res=run(a=='A',d);P=P.astype('<f4');assert np.isfinite(P).all()
  np.savez_compressed(o/f'{a}.npz',P=P,I=F)
  stats[a]=res|{'arraySHA':hf(o/f'{a}.npz'),'physicalFloat32P_SHA':ah(P),'I_SHA':ah(F)}
  print(a,res['optimizerStatus'],res['actualForwardCalls'],res['trainRMSE_mm'],res['trainMAE_mm'],res['elapsedS'],flush=True)
  Pall.append(P)
 wr(o/'fit.json',{'sourceFitInputSHA':hf(D/'observations'/f'{KEY}-fit-input.npz'),'protocolSHA':hf(D/'protocol.sha256'),'actualSourceStationsYmm':d['stationY'].tolist(),'observed2DIntervalsMM':d['obs'].tolist(),'observedTipMM':d['tipSupport'].tolist(),'status':stats,'peakRSSKiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'fitSawOnlyOrderedRootAndObservedMasks':'384² masks; no native target interior data'})
 wr(o/'freeze.json',{'preregLock':hf(D/'protocol.sha256'),'fitReceipt':hf(o/'fit.json'),'candidateFiles':{a:hf(o/f'{a}.npz')for a in ('A','B')},'originalTargetDecodedInFit':False,'sourceRootFloat32ExactB':bool(np.array_equal(Pall[1][:7],d['rootP'].astype('<f4')))})
 print('frozen',hf(o/'freeze.json'),flush=True)
if __name__=='__main__':main()
