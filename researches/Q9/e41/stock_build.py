import json,sys,base64
from pathlib import Path
from common import *
cfg=json.loads((D/'private-stock-cfg.json').read_text())
for role,r in cfg.items():r['assets']={'A':base64.b64encode(S[role].read_bytes()).decode(),'B':base64.b64encode((D/f'private-{role}-B.glb').read_bytes()).decode()}
Path(sys.argv[1]).joinpath('page.html').write_text('<!doctype html><meta charset="utf-8"><script>window.CFG='+json.dumps({'roles':cfg},separators=(',',':'))+'</script><script type="module">'+(D/'stock-bundle.js').read_text()+'</script>')
