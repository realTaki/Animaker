"""Check the mapping itself as well as the drawing. Angles estimated here are
rough endpoint-calibrated orthographic proxies, not recovered camera metadata."""
import base64,json,sys
from pathlib import Path
import numpy as np
def yaw_proxies(obs):
 def uv(p,k):return (np.array(p[k])-p['crown'])/(p['chin'][1]-p['crown'][1])
 keys=['nearIris','chin','mouth']; result={}
 for a,p in obs.items():
  ok=[k for k in keys if all(k in obs[z] for z in ('0','90',a))]
  front,side,target=[np.array([uv(row,k)[0] for k in ok]) for row in (obs['0'],obs['90'],p)]
  angles=np.linspace(0.,90.,181);yaw=np.deg2rad(angles[:,None]);loss=((np.cos(yaw)*front+np.sin(yaw)*side-target)**2).mean(axis=1)
  result[a]=float(angles[np.argmin(loss)])
 return result
def safety(s):
 h,w=s['grid'];x,y=np.array(s['bounds']).T
 F=(np.frombuffer(base64.b64decode(s['rg']),dtype=np.uint8).reshape(-1,h,w,2).astype(float)-128)*s['unit']
 dx=np.diff(F,axis=2)/(np.ptp(x)/(w-1));dy=np.diff(F,axis=1)/(np.ptp(y)/(h-1))
 # Each cell's Jacobian is affine for bilinear interpolation. Test all four corners
 # at all 21 interpolation amounts between each consecutive pair of keys.
 worst=1.
 for i in range(len(F)-1):
  for t in np.linspace(0,1,21):
   xx=(1-t)*dx[i]+t*dx[i+1];yy=(1-t)*dy[i]+t*dy[i+1]
   for X in (xx[:-1],xx[1:]):
    for Y in (yy[:,:-1],yy[:,1:]):
     worst=min(worst,float(((1+X[:,:,0])*(1+Y[:,:,1])-X[:,:,1]*Y[:,:,0]).min()))
 return round(worst,4)
if __name__=='__main__':
 from fit import load
 print('Degrees, approximate endpoint proxy:',yaw_proxies(load(sys.argv[1])))
 for p in sys.argv[2:]:
  out=safety(load(p));print(p,'min Jacobian',out);assert out>0.15
