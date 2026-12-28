"""Actual hard shared seam geometry, B versus C using exact same source edge IDs."""
import sys,json
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;R=H.parent;sys.path.insert(0,str(R));from glb_io import *
def main():
 fr=json.load(open(H/'freeze.json'));assert all(sha(H/k)==v for k,v in fr['files'].items())
 G=np.load(H/'C-geometry-private.npz');E=G['seamLowSourceIDs'];C=G['seamCandidateIDs'];res={}
 for arm,file,e in [('B',R/'candidate'/'B-actual.glb',E),('C',H/'C-actual.glb',C)]:
  j,b=read(file);n,pr,A,F,T=head(j,b);P=A['POSITION'].astype(float);F=F.astype(int);t=P[F];N=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);N/=np.linalg.norm(N,axis=1)[:,None];v=[]
  for i,k in e:
   ids=np.where((F==i).any(1)&(F==k).any(1))[0];assert len(ids)==2
   v.append(float(np.rad2deg(np.arccos(np.clip(N[ids[0]]@N[ids[1]],-1,1)))))
  res[arm]=dict(edgeCount=len(v),p50Deg=float(np.median(v)),p95Deg=float(np.quantile(v,.95)),maxDeg=max(v),anglesDeg=v)
 (H/'evaluation'/'shared-seam-result.json').write_text(json.dumps(dict(scope='Actual fixed seam pairs on same exact protected boundary IDs; true adjacent facet normals, evaluates local geometry not global C1 or optical contact guarantee.',freezeSHA256=sha(H/'freeze.json'),arms=res),indent=2))
 print({k:{n:v for n,v in r.items() if n!='anglesDeg'} for k,r in res.items()})
if __name__=='__main__':main()
