"""Private oracle category mask preparation ONLY, not correspondence or fit.
Actual source topology labels are used to isolate existing 20T components.
No source geometry is written, no copied texture, no game release.
"""
from pathlib import Path
import os
import json,hashlib
import numpy as np
from PIL import Image
from collections import defaultdict
R=Path(os.environ['ANIMAKER_Q2_TRUTH']);Out=R/'crease_scene_oracle_masks';Out.mkdir(exist_ok=True)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
r=np.load(R/'private-head-subset-source-PI.npz');P=r['P'];I=r['I'];pt=r['triangle_part'];fi=np.flatnonzero(pt==2);F=I[fi];ids=np.unique(F)
_,iv=np.unique(np.rint(P[ids]*1e7).astype(np.int64),axis=0,return_inverse=True);L=dict(zip(ids,iv));W=np.array([[L[q]for q in t]for t in F]);C=defaultdict(list)
for i,t in enumerate(W):
 for q in t:C[q].append(i)
left=set(range(len(F)));G=[]
while left:
 todo=[left.pop()];g=[]
 while todo:
  i=todo.pop();g.append(i)
  for q in W[i]:
   for j in C[q]:
    if j in left:left.remove(j);todo.append(j)
 if len(g)==20:G.append(fi[g])
assert len(G)==2
G=sorted(G,key=lambda g:P[I[g]].mean(1)[:,0].mean());receipt=json.load(open(R/'camera-and-source-receipt.json'));out={}
for section,rows in [('fit',[x for x in receipt['groups']['fit_horizontal']['face_bare']if x['yaw_deg'] in [0,-90,-45,45,90]]),('held_evaluation_only',receipt['groups']['held_yaw']['face_bare']+receipt['groups']['held_elevation']['face_bare'])]:
 out[section]=[]
 for i,v in enumerate(rows):
  f=v['files']['visible'];assert sha(R/f['path'])==f['sha256'];t=np.load(R/f['path'])['triangle_id']
  a={}
  for j,g in enumerate(G):
   m=np.isin(t,g);name=f'{section}-{i:02d}-component{j}.png';path=Out/name;Image.fromarray(m.astype(np.uint8)*255).save(path)
   a[str(j)]={'observation_mask':{'path':name,'sha256':sha(path)},'pixels':int(m.sum())}
  out[section].append({'yaw_deg':v['yaw_deg'],'elevation_deg':v['elevation_deg'],'instances':a,'evaluation_only_depth_id':f})
d={'scope':'PRIVATE oracle per-component semantic mask from actual original rendered triangle ID category grouping. No correspondence labels or source geometry passed into fit. Material Face_Eye two separate 20tri crease pieces; original source 1e-7m welded-position connectivity used solely to classify. No raw P/I copy.','sourceCameraReceiptSHA':sha(R/'camera-and-source-receipt.json'),'groups':out}
f=Out/'receipt.json';f.write_text(json.dumps(d,indent=2));print(f,sha(f))
