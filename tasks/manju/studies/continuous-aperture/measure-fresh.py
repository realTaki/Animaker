from pathlib import Path
import numpy as np,json
from PIL import Image
D=Path(__file__).resolve().parent;d=json.loads((D/'cage-inspect.json').read_text());M=np.load(D/'macro-fit.npz');N=np.load(D/'m5-carrier.npz');Ps=[np.asarray(d['headP']),M['high'],N['P']];Fs=[np.asarray(d['headF']),np.asarray(d['headF']),N['F']];cam=json.loads((D/'registered-cameras.json').read_text())['frames']
def contour(P,F,o,Y):
 E=np.unique(np.sort(np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]),axis=1),axis=0);a=np.deg2rad(o['yaw']);u=o['centerX']+264*(P[:,0]*np.cos(a)-P[:,2]*np.sin(a));v=180-(P[:,1]-o['centerY'])*264;v=v[E];u=u[E];dy=v[:,1]-v[:,0];out=[]
 for y in Y:
  m=(v.min(1)<=y)&(v.max(1)>=y)&(abs(dy)>1e-12)
  x=u[m,0]+(y-v[m,0])/dy[m]*(u[m,1]-u[m,0]);out.append([x.min(),x.max()]if len(x)else[float('nan')]*2)
 return np.array(out)
def dist(a,b):
 d=np.diff(b,axis=0);v=a[:,None]-b[:-1];t=np.clip((v*d).sum(2)/(d*d).sum(1),0,1);return np.sqrt(((v-t[:,:,None]*d)**2).sum(2)).min(1)
out={}
for f,o in cam.items():
 m=np.asarray(Image.open(D/'source'/f'whole-f{int(f):03}.png'))>128;R={}
 for k,Y in [('head',np.arange(o['crownTopRow']+4,305,2)),('lower',np.arange(244,307,2))]:
  s=np.array([[np.flatnonzero(m[y]).min(),np.flatnonzero(m[y]).max()+1] for y in Y]);z=[]
  for P,F in zip(Ps,Fs):
   q=contour(P,F,o,Y);e=np.concatenate([dist(np.c_[s[:,j],Y],np.c_[q[:,j],Y])for j in [0,1]]+[dist(np.c_[q[:,j],Y],np.c_[s[:,j],Y])for j in [0,1]]);z.append([float(e.mean()),float(np.percentile(e,95))])
  R[k]=z
 print(f,R);out[f]=R
(D/'m5-contour.json').write_text(json.dumps({'scope':'Actual original R85, M1 and independent fresh source-only head continuous before aperture cut; same historical estimated source cameras, no new held or ground truth depth; visible whole source above clothing only. Ear roots provisional.','results':out},indent=2))
