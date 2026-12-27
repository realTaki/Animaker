"""One actual private HJT crease layer: 2D-only narrow ribbon param study.
Same true horizontal 5 train and untouched 11 held cameras.
"""
from pathlib import Path
import os
import sys,json,hashlib
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from collections import defaultdict
from thin_curve_strip import *
D=Path(__file__).parent;Base=Path(os.environ['ANIMAKER_Q2_TRUTH'])
kind=sys.argv[1]if len(sys.argv)>1 else 'scene'
assert kind in ['scene','isolated']
R=Base/'crease_scene_oracle_masks'if kind=='scene'else Base/'isolated_crease20_private'
rp=R/('receipt.json'if kind=='scene'else 'camera-receipt.json');receipt0=json.loads(rp.read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
groups=receipt0['groups'if kind=='scene'else 'views'];meta={int(q['yaw_deg']):q for q in groups['fit']}
E=[-90,-45,45,90];assert set((q['yaw_deg'],q['elevation_deg'])for q in groups['held_evaluation_only']).isdisjoint(set((a,0)for a in [0,*E]))
O={}
for a in [0,*E]:
 for side,q in meta[a]['instances'].items():
  f=q['observation_mask'];assert sha(R/f['path'])==f['sha256']
  m=np.array(Image.open(R/f['path']).convert('L'))>127;O.setdefault(side,{})[a]=m
names=sorted(O,key=lambda k:np.where(O[k][0])[1].mean());assert len(names)==2
zprior=json.loads((D/'dense-track-prefit-frozen.json').read_text())['genericInitialZPx']
reports={};meshes={};mods={}
for i,k in enumerate(names):
 p,t,c,r,rec=prof(O[k][0]);meshes[i]=(p,t);reports[i]={'identityObservationLabel':k,'frontProfile':rec,'center':c.tolist(),'radii':r.tolist()};mods[i]={'flat':np.full(len(p),zprior)}
 for model in ['plane','curved']:
  d,report=fit_strip(O[k][0],O[k],E,c,r,zprior,model);reports[i][model]=report
  if d is not None:mods[i][model]=zprior+basis(p,c,r,model)@d
 print(i,reports[i],flush=True)
frozen={'scope':'Raw 2D isolated single-component labels. Missing columns and mismatched run/empty rows never filled in observations, continuous smooth strip is explicitly hypothesis justified by supplied component label only. Curve thickness fit to front observed width, no held optimization. Same original 5 known training views, 11 held. Plane3 vs cubic x + inclined y5 depth params, identical 17 stations / 32tri each. No GT geometry/depth read.','cameraReceiptSHA':sha(rp),'reports':reports,
 'candidate':{model:[dict(frontXY=meshes[i][0].tolist(),faces=meshes[i][1].tolist(),z=mods[i][model].tolist())for i in [0,1]]for model in ['flat','plane','curved']if all(model in mods[i]for i in [0,1])}}
fp=D/f'crease-{kind}-prefit.json';fp.write_text(json.dumps(frozen,indent=2,allow_nan=False));frozenSHA=sha(fp);print('FROZEN',frozenSHA,flush=True)
# Real GT/held data only after fit freeze.
src=Path(__file__).with_name('visible_hull.py').read_text().split('# Validate raster and camera')[0]
exec(src,globals()) # R aliases Base; restore input
R=Base/'crease_scene_oracle_masks'if kind=='scene'else Base/'isolated_crease20_private'
# Role-private geometry identity for old surrounding source occluders, NOT
# part of the candidate or training. Classify only if evaluating full scene.
if kind=='scene':
 fi=np.flatnonzero(Part==2);F=I[fi];ids=np.unique(F);_,iv=np.unique(np.rint(P[ids]/scale*1e7).astype(np.int64),axis=0,return_inverse=True);L=dict(zip(ids,iv));W=np.array([[L[q]for q in t]for t in F]);C=defaultdict(list)
 for j,t in enumerate(W):
  for q in t:C[q].append(j)
 left=set(range(len(F)));G=[]
 while left:
  todo=[left.pop()];g=[]
  while todo:
   j=todo.pop();g.append(j)
   for q in W[j]:
    for k in C[q]:
     if k in left:left.remove(k);todo.append(k)
  if len(g)==20:G.append(fi[g])
 assert len(G)==2
 excluded=np.concatenate(G);other=I[(Part<=6)&~np.isin(np.arange(len(I)),excluded)]
views=[]
for q in groups['held_evaluation_only']:
 a=q['yaw_deg'];b=q['elevation_deg'];gt=[];depth=[]
 for k in names:
  f=q['instances'][k]['observation_mask'];assert sha(R/f['path'])==f['sha256'];gt.append(np.array(Image.open(R/f['path']).convert('L'))>127)
  if kind=='isolated':
   f=q['instances'][k]['evaluation_only_depth_id'];assert sha(R/f['path'])==f['sha256'];z=np.asarray(np.load(R/f['path'])['depth'],float)*scale;depth.append(z)
 if kind=='scene':
  f=q['evaluation_only_depth_id'];assert sha(Base/f['path'])==f['sha256'];z=np.asarray(np.load(Base/f['path'])['depth'],float)*scale
  gt=[gt[0]|gt[1]];depth=[z];oc=zrender(P,other,a,b)
 else:oc=np.full((640,640),np.nan)
 views.append(dict(yaw=a,pitch=b,m=gt,depth=depth,occlusion=oc))
def compare(p,t,gt,zgt,occ,a,b):
 z=zrender(p,t,a,b);pr=np.isfinite(z)&(~np.isfinite(occ)|(z>occ+1e-5));both=pr&gt;union=pr|gt
 if gt.any()and pr.any():
  to_pr=nd.distance_transform_edt(~pr)[gt];to_gt=nd.distance_transform_edt(~gt)[pr];within=float(np.mean(to_pr<=1.01));pixdist=float((to_pr.mean()+to_gt.mean())/2)
 else:within=0. if gt.any()else None;pixdist=None
 near=vtkImplicitPolyDataDistance();near.SetInput(polydata(p,t));y,x=np.nonzero(gt);M,dd=basis(a,b) # actual camera basis from vh
 pts=(x+.5-320)[:,None]*M[0,:3]+(y+.5-320)[:,None]*M[1,:3]+zgt[y,x,None]*dd
 dist=np.array([abs(near.EvaluateFunction(q))/scale*1000 for q in pts]);err=(z[both]-zgt[both])/scale*1000
 row=dict(yaw=a,pitch=b,gtPixels=int(gt.sum()),predPixels=int(pr.sum()),actualEmptyFalsePositivePixels=int(pr.sum())if not gt.any()else None,maskIoU=float(both.sum()/union.sum())if union.any()else None,trueCoverage=float(both.sum()/gt.sum())if gt.any()else None,trueCoverageWithin1Px=within,symPixelDistancePx=pixdist,actualCommonDepthMAEMm=float(np.mean(abs(err)))if len(err)else None)
 return row,dist
out={}
for model,entries in frozen['candidate'].items():
 p0=[];t0=[];off=0;actual=[]
 for i,q in enumerate(entries):
  p,t,h=glb_roundtrip(D/f'crease-{kind}-{model}-{i}.glb',np.c_[q['frontXY'],q['z']],np.array(q['faces']),scale)
  p0.append(p);t0.append(t);actual.append({'sha':h,'geometry':topology(p,t)})
 rows=[];dist=[]
 for r in views:
  if kind=='scene':
   p=np.vstack(p0);t=np.vstack([t0[0],t0[1]+len(p0[0])])
   rr,a=compare(p,t,r['m'][0],r['depth'][0],r['occlusion'],r['yaw'],r['pitch']);rows.append(rr);dist.extend(a)
  else:
   for i in [0,1]:
    rr,a=compare(p0[i],t0[i],r['m'][i],r['depth'][i],r['occlusion'],r['yaw'],r['pitch']);rr['side']=i;rows.append(rr);dist.extend(a)
 summary={k:(float(np.mean(v))if(v:=[r[k]for r in rows if r[k]is not None])else None)for k in ['maskIoU','trueCoverage','trueCoverageWithin1Px','symPixelDistancePx','actualCommonDepthMAEMm']}
 out[model]={'actualParts':actual,'summary':summary,'actualEmptyViews':sum(not r['gtPixels']for r in rows),'emptyFalsePositivePixels':sum(r['predPixels']for r in rows if not r['gtPixels']),'visibleNearestMm':{'n':len(dist),'mean':float(np.mean(dist)),'p95':float(np.quantile(dist,.95))},'perView':rows}
 print(model,summary,out[model]['visibleNearestMm'],flush=True)
ret={'scope':frozen['scope'],'prefitSHA':frozenSHA,'fitReports':reports,'models':out}
fn=D/f'private-crease-{kind}-results.json';fn.write_text(json.dumps(ret,indent=2,allow_nan=False));print('receipt',sha(fn),flush=True)
