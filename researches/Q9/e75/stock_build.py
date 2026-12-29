from pathlib import Path
from qualify import SRC,D
import sys,json,base64,numpy as np
p=Path(sys.argv[1]);enc=lambda b:base64.b64encode(b).decode();z=np.load(D/'private-stock-expect.npz');r=json.loads((D/'stock-roster.json').read_text())
cfg={'asset':enc(SRC.read_bytes()),'markers':z['markers'].tolist(),'world':[enc(np.ascontiguousarray(x,'<f4').tobytes())for x in z['world']],'roster':r,'boardIndices':[0,1,2,3,5]}
(p/'page.html').write_text('<!doctype html><meta charset="utf-8"><script>window.CFG='+json.dumps(cfg,separators=(',',':'))+'</script><script type="module">'+(D/'stock-bundle.js').read_text()+'</script>')
