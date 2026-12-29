import sys,json,base64,numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent;p=Path(sys.argv[1]);z=np.load(D/'masks-private.npz');cfg={'center':z['center'].tolist(),'frame':z['frame'].tolist(),'assets':{n:base64.b64encode((D/(n+'.glb')).read_bytes()).decode()for n in ['source','A','B']}};p.joinpath('page.html').write_text('<!doctype html><meta charset="utf-8"><script>window.CFG='+json.dumps(cfg,separators=(',',':'))+'</script><script type="module">'+(D/'stock-bundle.js').read_text()+'</script>')
