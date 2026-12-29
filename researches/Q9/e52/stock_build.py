from pathlib import Path
import sys,numpy as np,json,base64
D=Path(__file__).resolve().parent;O=Path('${ANIMAKE_Q9_E3_ORIGINAL_STUDY}');p=Path(sys.argv[1]);enc=lambda b:base64.b64encode(b).decode()
s=np.load(D/'private-native-stock-read.npz');cameras=json.loads((D/'stock-camera.json').read_text())
assets={'T':O/'private/source.glb','A':D/'private-A.glb','B':D/'private-B.glb'}
ix=[next(i for i,x in enumerate(cameras)if x['label']==n)for n in ['rest','held_Bend90_.68','held_RaiseFlex_.82']]
cfg={'assets':{a:enc(f.read_bytes())for a,f in assets.items()},'expected':{a:[enc(np.ascontiguousarray(z,'<f4').tobytes())for z in s[a]]for a in assets},'cameras':cameras,'boardIndices':ix}
(p/'page.html').write_text('<!doctype html><meta charset="utf-8"><script>window.CFG='+json.dumps(cfg,separators=(',',':'))+'</script><script type="module">'+(D/'stock-bundle.js').read_text()+'</script>')
