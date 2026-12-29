from pathlib import Path
import sys,numpy as np,json,base64
D=Path(__file__).resolve().parent;C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');p=Path(sys.argv[1]);enc=lambda b:base64.b64encode(b).decode()
s=np.load(D/'private-stock-read.npz');cameras=json.loads((D/'stock-camera.json').read_text())
assets={'T':C/'dist/willow/willow-wardrobe.glb','A':D/'private-A.glb','B':D/'private-B.glb'}
ix=[next(i for i,x in enumerate(cameras)if x['label']==n)for n in ['native_default','Cloth_turn_0.28','Cloth_turn_0.73']]
cfg={'assets':{a:enc(f.read_bytes())for a,f in assets.items()},'expected':{a:[enc(np.ascontiguousarray(z,'<f4').tobytes())for z in s[a]]for a in assets},'cameras':cameras,'boardIndices':ix}
(p/'page.html').write_text('<!doctype html><meta charset="utf-8"><script>window.CFG='+json.dumps(cfg,separators=(',',':'))+'</script><script type="module">'+(D/'stock-bundle.js').read_text()+'</script>')
