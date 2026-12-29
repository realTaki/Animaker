from pathlib import Path
import sys,base64,json
D=Path(__file__).resolve().parent;p=Path(sys.argv[1]);cfg={'span':1.16,'views':[[25,0],[70,0],[115,0],[45,22]],'assets':{n:base64.b64encode((D/(n+'.glb')).read_bytes()).decode()for n in ['source','A','B']}};p.joinpath('page.html').write_text('<!doctype html><meta charset="utf-8"><script>window.CFG='+json.dumps(cfg,separators=(',',':'))+'</script><script type="module">'+(D/'stock-bundle.js').read_text()+'</script>')
