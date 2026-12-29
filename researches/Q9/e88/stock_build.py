from pathlib import Path
from compose_native import S,D
import sys,json,base64,numpy as np
p=Path(sys.argv[1]);enc=lambda b:base64.b64encode(b).decode();z=np.load(D/'private-stock-expect.npz');r=json.loads((D/'stock-roster.json').read_text());q=json.loads((D/'source-qualification.json').read_text());names=[x['native_name']+('.quaternion'if x['path']=='rotation'else'.position')for x in q['source_low_channels']]
cfg={'assets':{'A':enc(S.read_bytes()),'B':enc((D/'private-portable.glb').read_bytes())},'indices':{k[6:]:z[k].tolist()for k in z.files if k.startswith('index_')},'expected':{k:[enc(np.ascontiguousarray(x,'<f4').tobytes())for x in z[k]]for k in z.files if not k.startswith('index_')},'roster':r,'lowerTrackNames':names,'boardIndices':[1,2,4,5,8]}
(p/'page.html').write_text('<!doctype html><meta charset="utf-8"><script>window.CFG='+json.dumps(cfg,separators=(',',':'))+'</script><script type="module">'+(D/'stock-bundle.js').read_text()+'</script>')
