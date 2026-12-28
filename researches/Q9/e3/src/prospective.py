"""Read-only real local-domain eligibility, not a fourth mesh or result arm."""
from glb_io import GLB
from prepare import ROLE,gridmap
import numpy as np,json
from pathlib import Path
D=Path(__file__).parent
g=GLB(ROLE['willow']['file']);x={'node':289,'nu':6,'nv':31};m,rim,rh,ix,T=gridmap(g,x);p=g.arr(g.prim(289)['attributes']['POSITION']).astype(float);z=p[m].reshape(2,32,7,3)[1];a=z[:,0];b=z[:,-1];u=np.linspace(0,1,7);q=a[:,None]+(b-a)[:,None]*u[None,:,None];err=np.linalg.norm(q-z,axis=2)
r={'scope':'Read-only prospective local domain check; actual existing narrow Broad mantle facing r, no new candidate, no source fitting and not asserted pass. Matched authored longitudinal row correspondence before independent arc resampling.','node':289,'actualOriginalV':len(ix),'actualT':T,'widthMmMinMedianMax':np.percentile(np.linalg.norm(a-b,axis=1)*1000,[0,50,100]).tolist(),'matchedChordDistanceMmP0P50P95P100':np.percentile(err*1000,[0,50,95,100]).tolist(),'matchedMidlineChordDistanceMmP0P50P95P100':np.percentile(err[:,3]*1000,[0,50,95,100]).tolist()}
(D/'prospective-local-domain.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
