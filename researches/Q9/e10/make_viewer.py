from pathlib import Path
import subprocess,base64,argparse,json,hashlib
p=argparse.ArgumentParser();p.add_argument('--html',type=Path,required=True);p.add_argument('--fit',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True);a=p.parse_args()
root=Path(__file__).resolve().parent;cfg=json.loads((root/'config.json').read_text());src=json.loads((a.fit/'freeze.json').read_text());fr=next(x for x in src['conditions']if x['id']=='z0');out={}
assets=''
for arm in ['A','B']:
 b=(a.fit/f'z0-{arm}.glb').read_bytes();h=hashlib.sha256(b).hexdigest();assert h==fr[f'actual_{arm}_sha256'];out[arm]=h
 assets+=f'<script type="application/octet-stream" id="{arm}">'+base64.b64encode(b).decode()+'</script>'
bundle=subprocess.check_output([str(root/'node_modules/.bin/esbuild'),str(root/'viewer.ts'),'--bundle','--format=iife','--platform=browser','--minify','--log-level=warning'],cwd=root).decode().replace('</script','<\\/script')
a.html.write_text('<!doctype html><html><head><meta charset="utf-8"><title>BUILD</title><style>html,body{margin:0;overflow:hidden;background:#f2f1ed}canvas{display:block}</style></head><body>'+assets+'<script type="application/json" id="cfg">'+json.dumps(cfg)+'</script><script>'+bundle+'</script></body></html>')
a.manifest.write_text(json.dumps(out,indent=2)+'\n')
