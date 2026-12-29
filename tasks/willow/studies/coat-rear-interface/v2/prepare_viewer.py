from pathlib import Path
import sys,json,base64,math
from common import *
repo,wd,src,bundle=map(Path,sys.argv[1:]);sys.path.insert(0,str(repo/'base/qa'))
from render_views import Camera
obs=json.loads((wd/'observation.json').read_text());views=[]
for i,rect in enumerate(obs['raster_rects']):
 c,_=camera(obs,i,rect,Camera)
 views.append({'yaw':c.yaw,'target':c.target.tolist(),'span':c.span,'w':c.size[1],'h':c.size[0]})
cfg={'views':views,'source':'same prior actual camera gauge'}
(wd/'stock-config.json').write_text(json.dumps(cfg,indent=2)+'\n')
b64=lambda p:base64.b64encode(p.read_bytes()).decode()
(wd/'viewer.html').write_text(f'''<!doctype html><html><head><meta charset="utf-8"><style>html,body{{margin:0;padding:0;overflow:hidden;background:#f3f0eb}}canvas{{display:block}}</style></head><body><script id="config" type="application/json">{json.dumps(cfg)}</script><script id="groom" type="application/octet-stream">{b64(wd/'candidate.glb')}</script><script id="head" type="application/octet-stream">{b64(src)}</script><script>{bundle.read_text()}</script></body></html>''')
