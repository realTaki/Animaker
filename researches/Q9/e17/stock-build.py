from pathlib import Path
import sys,base64,json,numpy as np
D=Path(__file__).resolve().parent;p=Path(sys.argv[1]);a=np.load(D/'observation/rig-only.npz');cfg={'origin':a['origin'].tolist(),'assets':{n:base64.b64encode((D/(n+'.glb')).read_bytes()).decode()for n in ['truth','A','B']},'context':base64.b64encode((D/'context.glb').read_bytes()).decode()};p.joinpath('page.html').write_text('<!doctype html><meta charset="utf-8"><script>window.CFG='+json.dumps(cfg,separators=(',',':'))+'</script><script type="module">'+(D/'stock-bundle.js').read_text()+'</script>')
