from pathlib import Path
import sys,json,base64
B,wd,bundle=map(Path,sys.argv[1:])
cfg=json.loads((wd/'stock-config.json').read_text())
b64=lambda p:base64.b64encode(p.read_bytes()).decode()
(wd/'viewer.html').write_text(f'<!doctype html><html><head><meta charset="utf-8"><style>html,body{{margin:0;padding:0;overflow:hidden;background:#f3f0eb}}canvas{{display:block}}</style></head><body><script id="config" type="application/json">{json.dumps(cfg)}</script><script id="groom" type="application/octet-stream">{b64(wd/"candidate.glb")}</script><script id="head" type="application/octet-stream">{b64(B)}</script><script>{bundle.read_text()}</script></body></html>')
