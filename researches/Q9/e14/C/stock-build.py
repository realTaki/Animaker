import base64,sys,json,numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent;A=Path(sys.argv[1]);p=Path(sys.argv[2]);js=Path(sys.argv[3]).read_text();cfg={'origin':np.load(A/'observation/rig-only.npz')['origin'].tolist(),'assets':{n:base64.b64encode(((A if n!='C'else D)/(n+'.glb')).read_bytes()).decode()for n in ['truth','A','B','C']}};p.joinpath('page.html').write_text('<!doctype html><meta charset="utf-8"><script>window.CFG='+json.dumps(cfg,separators=(',',':'))+'</script><script type="module">'+js+'</script>')
