"""Exact prior native Three stock GLTFLoader/mixer/camera only; replace 13k with C."""
import base64,json,sys
from pathlib import Path
D=Path(__file__).resolve().parent;O=Path(sys.argv[1]);dest=Path(sys.argv[2]);js=Path(sys.argv[3]).read_text()
assets=[('PC-original-copy',O/'PC-original-copy.glb'),('PC-12126',O/'PC-12126.glb'),('C-12126',D/'C-12126.glb'),('Mobile-original-copy',O/'Mobile-original-copy.glb')]
cfg={'assets':{n:base64.b64encode(p.read_bytes()).decode()for n,p in assets}}
(dest/'page.html').write_text('<!doctype html><meta charset="utf-8"><script>window.CFG='+json.dumps(cfg,separators=(',',':'))+'</script><script type="module">'+js+'</script>')
