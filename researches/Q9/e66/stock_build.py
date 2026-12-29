from pathlib import Path
import sys,numpy as np,json,base64
D=Path(__file__).resolve().parent;p=Path(sys.argv[1]);enc=lambda b:base64.b64encode(b).decode();z=np.load(D/'private-stock-expected.npz');roster=json.loads((D/'stock-roster.json').read_text())
cfg={'assets':{a:enc((D/f'private-{a}.glb').read_bytes())for a in 'AB'},'expected':{k:[enc(np.ascontiguousarray(a,'<f4').tobytes())for a in z[k]]for k in z.files},'roster':roster,'boardIndices':[0,3,4]}
(p/'page.html').write_text('<!doctype html><meta charset="utf-8"><script>window.CFG='+json.dumps(cfg,separators=(',',':'))+'</script><script type="module">'+(D/'stock-bundle.js').read_text()+'</script>')
