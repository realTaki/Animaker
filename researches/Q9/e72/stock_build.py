from pathlib import Path
import numpy as np,json,sys,base64
from qualify_interval import SRC
D=Path(__file__).resolve().parent;p=Path(sys.argv[1]);enc=lambda b:base64.b64encode(b).decode();z=np.load(D/'private-stock-expected.npz');r=json.loads((D/'stock-roster.json').read_text())
assets={'T':SRC,'A':D/'private-A.glb','B':D/'private-B.glb'};cfg={'assets':{k:enc(f.read_bytes())for k,f in assets.items()},'expected':{k:[enc(np.ascontiguousarray(a,'<f4').tobytes())for a in z[k]]for k in z.files},'roster':r,'boardIndices':[0,2,4]}
(p/'page.html').write_text('<!doctype html><meta charset="utf-8"><script>window.CFG='+json.dumps(cfg,separators=(',',':'))+'</script><script type="module">'+(D/'stock-bundle.js').read_text()+'</script>')
