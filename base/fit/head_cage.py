"""Fit one stationary coarse head cage to a calibrated multi-view set. No
flow, per-frame warps or per-frame head pose correction. Camera angles and
valid edge bands come from the acquisition, not image sequencing. Physical
coordinates are metres, control offsets are millimetres.
"""
import json, math, struct
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares

def load_head(path,node='Face',feature=200):
 data=Path(path).read_bytes();n=struct.unpack_from('<I',data,12)[0];j=json.loads(data[20:20+n]);buf=data[28+n:]
 def a(i):
  q=j['accessors'][i];v=j['bufferViews'][q['bufferView']];t={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4}[q['type']];typ={5126:'<f4',5123:'<u2',5125:'<u4',5121:'u1'}[q['componentType']];dt=np.dtype(typ)
  return np.ndarray((q['count'],t),dtype=dt,buffer=buf,offset=v.get('byteOffset',0)+q.get('byteOffset',0),strides=(v.get('byteStride',dt.itemsize*t),dt.itemsize))
 o=next(o for o in j['nodes'] if o.get('name')==node);m=j['meshes'][o['mesh']]['primitives'][0];p=a(m['attributes']['POSITION']).astype('f8');i=a(m['indices']).reshape(-1,3) if 'indices' in m else np.arange(len(p)).reshape(-1,3)
 if feature is not None:i=i[np.all(a(m['attributes']['TEXCOORD_0'])[i,0]<feature,axis=1)]
 return p[i]

def section(tris,y):
 q=tris[(tris[:,:,1].min(1)<=y)&(tris[:,:,1].max(1)>y)];out=[]
 for i in range(3):
  a,b=q[:,i],q[:,(i+1)%3];v=(a[:,1]>y)!=(b[:,1]>y);a,b=a[v],b[v]
  if len(a):out.append(a+(b-a)*((y-a[:,1])/(b[:,1]-a[:,1]))[:,None])
 return np.concatenate(out) if out else np.empty((0,3))

def basis(t,N,mirror=False):
 t=np.clip(t,0,1)*(N-1);i=np.floor(t).astype(int);u=t-i
 I=np.stack([i-1,i,i+1,i+2],-1)
 I=np.where(I<0,-I,np.where(I>N-1,2*(N-1)-I,I)) if mirror else np.clip(I,0,N-1)
 W=np.stack([(1-u)**3/6,(3*u**3-6*u*u+4)/6,(-3*u**3+3*u*u+3*u+1)/6,u**3/6],-1)
 A=np.zeros((len(t),N));np.add.at(A,(np.repeat(np.arange(len(t)),4),I.flatten()),W.flatten());return A

def cage_rows(p,cfg,lift):
 lo,hi=cfg['restY'];R,C=np.shape(cfg['radialMm']);h=np.clip((hi+lift-p[:,1])/(hi-lo),0,1)
 v=basis(h,R);zc=v@np.array(cfg['centerZ']);xx=p[:,0];zz=p[:,2]-zc;rr=np.hypot(xx,zz);az=np.arctan2(abs(xx),zz)/np.pi;b=basis(az,C,True);u=np.minimum(1,rr/((hi-lo)*.15));tip=np.minimum(1,np.minimum(h,1-h)/.075)
 weights=(v[:,:,None]*b[:,None,:]).reshape(-1,R*C)*(u*u*(3-2*u)*tip*tip*(3-2*tip))[:,None]
 return weights,xx/np.maximum(rr,1.e-8),zz/np.maximum(rr,1.e-8)

def fit_cage(tri,cfg,observations,lift=.038,bound=6.0):
 # Repeated IRLS updates of the true active silhouette points. Unlike fitting
 # the front outline and revolving it, ANY point can become the tangent.
 R,C=np.shape(cfg['radialMm']);K=R*C;lo,hi=cfg['restY']
 sec={h:section(tri,hi+lift-h*(hi-lo)) for h in set(o['h'] for o in observations)}
 wk={h:cage_rows(p,cfg,lift) for h,p in sec.items()}
 samples=[];rows=[];target=[];views=[];weights=[]
 for o in observations:
  p=sec[o['h']];W,ux,uz=wk[o['h']];rad=np.deg2rad(o['yaw']);s,c=np.sin(rad),np.cos(rad);arr=p[:,0]*c-p[:,2]*s
  samples.append((arr*1000,W*(ux*c-uz*s)[:,None],o['side']))
  target.append(o['uMm']);views.append([1.,c,s]);weights.append(o.get('weight',1))
 target=np.array(target);views=np.array(views);weights=np.array(weights);train=np.array([o['split']=='fit' for o in observations])
 C2=[];I=np.eye(K).reshape(R,C,K)
 # Thin, smooth cage. Strong vertical and angular second differences, and
 # zero normal derivative at the anterior/posterior symmetry meridians.
 C2.extend((I[2:]-2*I[1:-1]+I[:-2]).reshape(-1,K)*1.5)
 C2.extend((I[:,2:]-2*I[:,1:-1]+I[:,:-2]).reshape(-1,K)*.95)
 C2.extend((I[:,1]-I[:,0])*.35);C2.extend((I[:,-1]-I[:,-2])*.35)
 C2.extend(I[0]*1.3);C2.extend(I[-1]*1.1);C2.extend(np.eye(K)*.50);D=np.array(C2)
 x=np.zeros(K+3);lb=np.r_[np.full(K,-bound),[-10,-12,-15]];ub=-lb
 hist=[]
 def tangent(x):
  vals=[];jac=[]
  for rest,W,side in samples:
   u=rest+W@x[:K];idx=np.argmin(u) if side=='L' else np.argmax(u);vals.append(u[idx]);jac.append(W[idx])
  return np.array(vals)+views@x[K:],np.c_[np.array(jac),views]
 # First fix only a single projection origin across every view, then fit shape.
 base,J=tangent(x);x[K:]=np.linalg.lstsq(views[train],(target-base)[train],rcond=None)[0];baseline=tangent(x)[0]
 for it in range(10):
  pred,J=tangent(x);i=train;res=pred-target;weight=np.sqrt(weights*np.minimum(1,2.5/np.maximum(.001,abs(res))))
  m=np.vstack([J[i]*weight[i,None],np.c_[D,np.zeros((len(D),3))]]);br=np.r_[(target-pred+J@x)[i]*weight[i],np.zeros(len(D))]
  fit=least_squares(lambda v:m@v-br,x,jac=lambda v:m,bounds=(lb,ub),ftol=1.e-6,xtol=1.e-6,max_nfev=50)
  dx=fit.x-x;x=x+(1 if it==0 else .78)*dx;hist.append(float(np.mean(abs(res[i]))))
  if np.max(abs(dx))<.006:break
 pred,J=tangent(x);res=lambda xs:[round(float(np.mean(abs(xs[k]-target[k]))),3) for k in [train,~train]]
 return x[:K].reshape(R,C),{'baselineMm':res(baseline),'fitMm':res(pred),'globalOriginMm':x[K:].round(4).tolist(),'iterations':hist,'predictedMm':pred.round(3).tolist(),'beforeMm':baseline.round(3).tolist(),'controlMaxMm':float(max(abs(x[:K])))}
