from pathlib import Path
import sys,json,base64
D=Path(__file__).resolve().parent;p=Path(sys.argv[1]);E=Path(sys.argv[2]);q=json.load(open(E/'qualification-result-private.json'));x={'span':q['camera']['span_m'],'views':[[15.9375,15],[135.9375,20],[255.9375,18]],'assets':{n:base64.b64encode((D/(n+'.glb')).read_bytes()).decode()for n in ['truth','A','B']}}
p.joinpath('page.html').write_text('<!doctype html><meta charset="utf-8"><body><script>window.CFG='+json.dumps(x,separators=(',',':'))+'</script><script>'+ (D/'stock.bundle.js').read_text()+'</script>')
