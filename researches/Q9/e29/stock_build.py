import json,base64,sys
from pathlib import Path
import numpy as np
from constants import *
sys.path.insert(0,str(CANON/'base/qa'))
from posed_glb import PosedGLB
g=PosedGLB(SOURCE);p=Path(sys.argv[1]);r=np.load(ROOT/'private-sim-raw.npz');E=sorted(set(HELD+REST_CHECK));enc=lambda b:base64.b64encode(b).decode()
conf={'center':CENTER,'span':SPAN,'clip':CLIP,'assets':{'A':enc(SOURCE.read_bytes()),'B':enc((ROOT/'private-candidate.glb').read_bytes())},'meshes':{n:g.nodes[i]['mesh']for i,k,n,x in g.surfaces()if n in OWNED},'readFrames':E,'boardFrames':[18,41,82],'yaws':CAMERAS,'expected':{f:{n:enc(np.ascontiguousarray(r[n][f-FIRST],'<f4').tobytes())for n in OWNED}for f in E}}
p.joinpath('page.html').write_text('<!doctype html><meta charset="utf-8"><script>window.CFG='+json.dumps(conf,separators=(',',':'))+'</script><script type="module">'+(ROOT/'stock-bundle.js').read_text()+'</script>')
