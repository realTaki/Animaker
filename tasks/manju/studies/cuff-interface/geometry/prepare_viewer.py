from pathlib import Path
import sys,json,base64
import numpy as np
repo,source,wd,bundle,screen=map(Path,sys.argv[1:]);sys.path.insert(0,str(repo/'base/qa'))
from posed_glb import PosedGLB
m=PosedGLB(source);rest={p.name:p for p in m.parts()};wave={p.name:p for p in m.parts(clip='Gentle wave and return',time=.5)}
views=[]
for yaw,side,clip,t in [(0,'L',None,0),(0,'R',None,0),(90,'L',None,0),(45,'L','Gentle wave and return',.5)]:
 p=(wave if clip else rest)['sleeve.cuff.'+side+'/0'];c=p.points[:18].mean(0);views.append({'yaw':yaw,'side':side,'clip':clip,'time':t,'target':c.tolist(),'span':.18})
cfg={'views':views};(wd/'stock-config.json').write_text(json.dumps(cfg,indent=2)+'\n');b64=lambda p:base64.b64encode(p.read_bytes()).decode()
screen.write_text(f'<!doctype html><html><head><meta charset="utf-8"><style>html,body{{margin:0;padding:0;overflow:hidden;background:#f3f0eb}}canvas{{display:block}}</style></head><body><script id="config" type="application/json">{json.dumps(cfg)}</script><script id="groom" type="application/octet-stream">{b64(wd/"candidate.glb")}</script><script id="head" type="application/octet-stream">{b64(source)}</script><script>{bundle.read_text()}</script></body></html>')
