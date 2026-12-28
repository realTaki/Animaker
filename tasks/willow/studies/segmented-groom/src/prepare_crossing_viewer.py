import os
from pathlib import Path
import base64,sys
D=Path(__file__).resolve().parent.parent/'dist';id=sys.argv[1];head=Path(os.environ['WILLOW_HEAD_GLB']);groom=D/f'willow-segmented-{id}-fixed-pigment.glb';js=(D/'viewer-crossings.js').read_text();out=D/f'viewer-{id}-crossing.html';out.write_text('<html><head><title>loading</title></head><body>'+''.join(f'<script type="application/octet-stream" id="{key}">'+base64.b64encode(p.read_bytes()).decode()+'</script>'for key,p in [('head',head),('groom',groom)])+'<script>'+js+'</script></body></html>');print(out)
