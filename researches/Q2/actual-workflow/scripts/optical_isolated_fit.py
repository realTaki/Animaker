"""Controlled HJT wardrobe-style isolated actual EyeStar 2D oracle.
Same 5 primary training cameras and same 11 held camera roster as existing
visible-only test. No new source download or source mesh copying.
"""
from pathlib import Path
import os
import sys,json,hashlib,time
import numpy as np
from PIL import Image
from isolated_optical_design import *
D=Path(__file__).parent;R=Path(os.environ['ANIMAKER_Q2_TRUTH'])/'isolated_eyestar_private'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
rp=R/'camera-receipt.json';d=json.loads(rp.read_text());assert sha(rp)=='d2889fbe99a9c62cee1a06af4065a968c7514abb6151fc531e33daf65240bae1'
prior=json.loads((D/'optical-visible-prefit.json').read_text());END=[-90,-45,45,90]
assert set((q['yaw_deg'],q['elevation_deg'])for q in d['views']['held_evaluation_only'])==set(map(tuple,prior['heldExcluded']))
meta={int(q['yaw_deg']):q for q in d['views']['fit']};assert len(meta)==11
assert not set((a,0)for a in [0,*END])&set(map(tuple,prior['heldExcluded']))
O={}
for a in [0,*END]:
 for side,f in meta[a]['instances'].items():
  m=f['observation_mask'];assert sha(R/m['path'])==m['sha256'];O.setdefault(side,{})[a]=np.array(Image.open(R/m['path']).convert('L'))>127
# Sort purely by front 2D observed centers; names are source's isolation
# channel metadata, not their hidden rest vertex positions.
names=sorted(O,key=lambda k:np.where(O[k][0])[1].mean());zprior=prior['frontChart']['0']['plane']['genericPriorZPx']
reports={};meshes={};models={}
for i,k in enumerate(names):
 p,t,m=boundary_mesh(O[k][0]);meshes[i]=(p,t);reports[i]={'instanceObservationLabel':k,'frontMesh':m};models[i]={'flat':np.full(len(p),zprior)}
 for name in ['plane','quadratic']:
  coef,mm,c,r=fit_depth(O[k][0],O[k],END,name,zprior);reports[i][name]=mm
  if coef is not None:models[i][name]=zprior+feature(p,c,r,name)@coef
frozen={'sourceIsolationReceiptSHA':sha(rp),'fit':reports,'training':[0,*END],'heldRoster':prior['heldExcluded'],'candidates':{name:[dict(frontXY=meshes[i][0].tolist(),faces=meshes[i][1].tolist(),z=models[i][name].tolist())for i in [0,1]]for name in ['flat','plane','quadratic']if all(name in models[i]for i in [0,1])}}
fp=D/'optical-isolated-prefit.json';fp.write_text(json.dumps(frozen,indent=2,allow_nan=False));prefitSHA=sha(fp)
print('frozen',prefitSHA,flush=True)
# Compare against prior observed mask result post-frozen. Exact candidate
# equality means isolation did not add useful training information here.
exactMatches={k:frozen['candidates'][k]==prior['candidates'][k]for k in frozen['candidates']}
print('candidate exact equality to scene-visible-only',exactMatches,flush=True)
# Actual source depth / held camera masks only accessed here.
isoR=R
src=Path(__file__).with_name('visible_hull.py').read_text().split('# Validate raster and camera')[0]
exec(src,globals())
held={}
for i,k in enumerate(names):
 a=[]
 for q in d['views']['held_evaluation_only']:
  f=q['instances'][k];m=f['observation_mask'];dep=f['evaluation_only_depth_id']
  assert sha(isoR/m['path'])==m['sha256']and sha(isoR/dep['path'])==dep['sha256']
  mask=np.array(Image.open(isoR/m['path']).convert('L'))>127;depth=np.asarray(np.load(isoR/dep['path'])['depth'],float)*scale
  assert np.array_equal(mask,np.isfinite(depth))
  a.append(dict(yaw=q['yaw_deg'],pitch=q['elevation_deg'],m=mask,depth=depth))
 held[i]=a
results={};allEach={}
for name,entries in frozen['candidates'].items():
 rows=[];allD=[];allE=[];components=[]
 for i,entry in enumerate(entries):
  p,t,h=glb_roundtrip(D/f'optical-isolated-{name}-{i}.glb',np.c_[entry['frontXY'],entry['z']],np.array(entry['faces']),scale)
  components.append({'sha':h,'geometry':topology(p,t),'sameActualGLBAsVisibleOnly':h==sha(D/f'optical-visible-{name}-{i}.glb')})
  near=vtkImplicitPolyDataDistance();near.SetInput(polydata(p,t))
  for j,r in enumerate(held[i]):
   z=zrender(p,t,r['yaw'],r['pitch']);g=r['m'];pred=np.isfinite(z);inter=g&pred;union=g|pred
   y,x=np.nonzero(g)
   mat,a=basis(r['yaw'],r['pitch']);xyz=(x+.5-320)[:,None]*mat[0,:3]+(y+.5-320)[:,None]*mat[1,:3]+r['depth'][y,x,None]*a
   dist=np.array([abs(near.EvaluateFunction(q))/scale*1000 for q in xyz]);e=(z[inter]-r['depth'][inter])/scale*1000
   allD.extend(dist.tolist());allE.extend(e.tolist())
   rows.append({'side':i,'yaw':r['yaw'],'pitch':r['pitch'],'actualPixels':int(g.sum()),'predictedPixels':int(pred.sum()),'falsePositiveEmptyViewPixels':int(pred.sum())if not g.any()else None,'semanticIoU':float(inter.sum()/union.sum())if union.any() else None,'trueCoverage':float(inter.sum()/g.sum())if g.any()else None,'commonDepthMaemm':float(np.mean(abs(e)))if len(e)else None,'directedVisibleNearestMeanMm':float(dist.mean())if len(dist)else None})
 summary={k:(float(np.mean(v))if (v:=[x[k]for x in rows if x[k] is not None])else None)for k in ['semanticIoU','trueCoverage','commonDepthMaemm']}
 results[name]={'components':components,'held':{'mean':summary,'emptyActualInstanceViews':sum(not q['actualPixels']for q in rows),'actualEmptyWithPredictedPixels':sum(q['actualPixels']==0 and q['predictedPixels']>0 for q in rows),'emptyActualFalsePositivePixels':sum(q['predictedPixels']for q in rows if not q['actualPixels']),'sourceVisibleNearestMm':{'n':len(allD),'mean':float(np.mean(allD)),'p95':float(np.quantile(allD,.95))},'rows':rows}}
 print(name,results[name]['held']['mean'],results[name]['held']['sourceVisibleNearestMm'],results[name]['held']['emptyActualInstanceViews'],results[name]['held']['actualEmptyWithPredictedPixels'],flush=True)
report={'scope':'Private known-3D actual isolated EyeStar rendering (oracle visibility/category), same true cameras and 5 primary train/11 holdout as scene-visible result. Fit consumes actual 2D masks only; no GT source mesh/depth or held masks until candidates freeze. No new downloaded data or licensed asset release. Both empty views not awarded automatic IoU1; explicit empty actual view false positive counts.','prefitSHA':prefitSHA,'sameCandidateAsSceneVisibleOnly':exactMatches,'fit':reports,'models':results}
o=D/'private-optical-isolated-results.json';o.write_text(json.dumps(report,indent=2,allow_nan=False));print('receipt',sha(o),flush=True)
