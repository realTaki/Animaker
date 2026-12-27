from pathlib import Path
import sys,json,hashlib
import numpy as np
from scipy.optimize import least_squares
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'base/qa'));from topology_gate import GLB
asset=Path(sys.argv[1]);g=GLB(asset);profile=json.loads(Path(sys.argv[2]).read_text());obs=profile['observations']
def center(n):
 p=np.array(g.sample(n,0)['pos']);return (p.min(0)+p.max(0))/2
for a in obs:
 X=np.array([center(n)for n in a['names']]);X[:,1]-=1.59;Y=np.array(a['source']);w=np.array(a['weights']);ids=a['fit'];seed=a['seed']
 def project(p):
  ya,pi,ro=np.deg2rad(p[:3]);s,c=np.sin(ya),np.cos(ya);si,co=np.sin(pi),np.cos(pi)
  right=np.array([c,0,-s]);up=np.array([-s*si,co,-c*si]);q=X@np.array([right,-up]).T
  r,s=np.cos(ro),np.sin(ro);return q@np.array([[r,s],[-s,r]])*p[3]+p[4:]
 def solve(use,fixed=None):
  def fun(p):
   if fixed is not None:p=np.insert(p,0,fixed)
   return (w[use,None]*(project(p)[use]-Y[use])).ravel()
  s=seed;lo=[-75,-28,-50,.45*seed[3],seed[4]-140,seed[5]-140];hi=[75,28,50,2.0*seed[3],seed[4]+140,seed[5]+140]
  if fixed is not None:s=s[1:];lo=lo[1:];hi=hi[1:]
  fit=least_squares(fun,s,bounds=(lo,hi),loss='soft_l1',f_scale=2.5);p=np.insert(fit.x,0,fixed)if fixed is not None else fit.x;q=project(p);r=np.linalg.norm(q-Y,axis=1)
  hold=[i for i in range(len(r))if i not in use]
  return{'camera':p.tolist(),'projected':q.tolist(),'residualPx':r.tolist(),'fitRms':float(np.sqrt(np.mean(r[use]**2))),'heldoutRms':float(np.sqrt(np.mean(r[hold]**2)))if hold else None}
 a['result']=solve(ids);a['fixedYaw']={str(v):solve(ids,v)for v in [-60,-30,-15,0,15,30,60]};a['worldXYZ']=X.tolist();a.pop('seed')
 print(a['time'],np.round(a['result']['camera'],3),a['result']['fitRms'],a['result']['heldoutRms'])
r={'assetSHA':hashlib.sha256(g.raw).hexdigest(),'cameraSchema':['yawDeg','pitchDeg','rollDeg','scalePxPerModelUnit','centerX','centerY'],'origin':[0,1.59,0],'observations':obs,'limits':'Manually observed approximate visible landmarks on stylized reference frames, no true camera. Ear centers approximate, partial irises estimate center; independently held-out ear landmarks and jaw contour rows not used in fit.'}
Path(sys.argv[3]).write_text(json.dumps(r,indent=2)+'\n')
