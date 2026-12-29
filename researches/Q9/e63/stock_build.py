from pathlib import Path
import sys,numpy as np,json,base64
D=Path(__file__).resolve().parent;p=Path(sys.argv[1]);enc=lambda b:base64.b64encode(b).decode()
z=np.load(D/'private-stock-expected.npz');roster=json.loads((D/'stock-roster.json').read_text());assets={a:D/f'private-{a}.glb'for a in 'AB'}
cfg={'assets':{k:enc(f.read_bytes())for k,f in assets.items()},'expected':{a:[enc(np.ascontiguousarray(x,'<f4').tobytes())for x in z[a]]for a in 'AB'},'roster':roster}
(p/'page.html').write_text('<!doctype html><meta charset="utf-8"><script>window.CFG='+json.dumps(cfg,separators=(',',':'))+'</script><script type="module">'+(D/'stock-bundle.js').read_text()+'</script>')
