from pathlib import Path
import sys,json,os
import numpy as np
D=Path(__file__).parent;R=Path(os.environ.get('E13_REPO','/home/ubuntu/animaker-migration62/consolidated-role-worktree'));sys.path.insert(0,str(R/'base/qa'))
from strict_crossing_gate import exact
z=np.load(D/'B-anatomy.npz');base=z['P'].astype(float);M=z['M'].astype(float);parts=json.loads((D/'B-parts.json').read_text())['parts'];f=np.vstack([z[a['name']]for a in parts]);lab=np.concatenate([np.full(len(z[a['name']]),a['name'])for a in parts])
states={'neutral':base,'half':M[0],'near':M[1],'small':M[2],'wide':M[3],'combined':M[1]+M[3]-base}
out={}
for n,p in states.items():
 t=p[f];ar=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1);cross=exact(p,f,np.ones(len(f),bool));groups={}
 for a,b in cross:
  k=' / '.join(sorted([lab[a],lab[b]]));groups[k]=groups.get(k,0)+1
 out[n]={'strict':len(cross),'groups':groups,'degenerate':int((ar<1e-12).sum()),'minArea':float(ar.min()/2)}
 print(n,out[n],flush=True)
(D/'B-quick-physical.json').write_text(json.dumps(out,indent=2)+'\n')
