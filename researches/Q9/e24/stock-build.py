"""Prepare only ordinary static native full8 snapshots already frozen by exact held evaluation."""
import sys,hashlib,base64,json
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent;out=Path(sys.argv[1]);sys.path.insert(0,'${ANIMAKE_HISTORICAL_REPO_ROOT}/base/qa')
from posed_glb import PosedGLB
def sha(b):return hashlib.sha256(b).hexdigest()
cfg={'assets':{},'sha':{},'expected':{},'A_equals_B_native':sha((D/'private/A.glb').read_bytes())==sha((D/'private/B.glb').read_bytes()),'A_equals_B_static':{}}
for pose in ('rest','left_forward40','mixed_walk'):
 f=D/'private'/f'A-{pose}-static.glb';b=D/'private'/f'B-{pose}-static.glb';cfg['A_equals_B_static'][pose]=sha(f.read_bytes())==sha(b.read_bytes())
 for k in ('source','A'):
  id=k+'-'+pose;f=D/'private'/f'{id}-static.glb';raw=f.read_bytes();cfg['assets'][id]=base64.b64encode(raw).decode();cfg['sha'][id]=sha(raw);g=PosedGLB(f);cfg['expected'][id]={n.split('/')[0]:sha(g.array(p['attributes']['POSITION']).astype('<f4').tobytes())for _,_,n,p in g.surfaces()}
(out/'page.html').write_text('<!doctype html><meta charset="utf-8"><script>window.CFG='+json.dumps(cfg,separators=(',',':'))+'</script><script type="module">'+(D/'stock-bundle.js').read_text()+'</script>')
