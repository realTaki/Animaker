"""EVALUATION ONLY of both jointly frozen 97V/168T candidates.
Fresh held source rasters generated independently *after* immutable joint
freeze. Never changes fitted parameters, candidate mesh or camera roster.
"""
from pathlib import Path
import os
import json,hashlib,sys,struct
import numpy as np
from collections import defaultdict
D=Path(__file__).parent;Base=Path(os.environ['ANIMAKER_Q2_TRUTH']);Study=Base/'isolated_iris60_multiaxis'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
fp=D/'iris-multiaxis-joint-frozen.json';fixed=json.loads(fp.read_text());assert sha(fp)==os.environ.get('ANIMAKER_Q2_IRIS_FREEZE','f72e7b691d827a7d58cc32db6fcfa261ab9d30573d04345d24891236400bb276')
# Explicit independent evaluator-only file path supplied only after freeze.
hp=Path(sys.argv[1]);h=json.loads(hp.read_text())
print('held receipt',hp,sha(hp),'keys',list(h),flush=True)
# These keys are adjusted to the independently returned receipt schema.
seal=json.loads((Study/'reserved-held-roster.json').read_text())
assert sha(Study/'reserved-held-roster.json')==fixed['independentFreshHeldRosterSealSHA']
# Require exact fresh roster and source identity; no old held view replay.
hv=h['views'];angles=[(q['yaw_deg'],q['elevation_deg'])for q in hv]
assert angles==list(map(tuple,seal['held_camera_angles'])) and set(angles).isdisjoint(set(map(tuple,fixed['trainingAngles'])))
assert len(angles)==10 and not seal['held_overlap_history']
# Verify explicit receipt contains matching immutable joint freeze hash,
# regardless of human-readable field naming.
assert fixed['independentFreshHeldRosterSealSHA'] in json.dumps(h)
assert sha(fp) in json.dumps(h)
# Actual source GT accessed only here after freeze.
src=Path(__file__).with_name('visible_hull.py').read_text().split('# Validate raster and camera')[0]
exec(src,globals())
sys.path.insert(0,os.path.join(os.environ['ANIMAKER_Q2_REPO'],'base/qa'))
from strict_crossing_gate import exact,cross_exact
def read(path):
 b=path.read_bytes();n=struct.unpack_from('<I',b,12)[0];j=json.loads(b[20:20+n]);bb=b[28+n:]
 def a(k):
  x=j['accessors'][k];v=j['bufferViews'][x['bufferView']];dt=np.dtype({5126:'<f4',5125:'<u4'}[x['componentType']]);nc={'VEC3':3,'SCALAR':1}[x['type']]
  return np.ndarray((x['count'],nc),dt,bb,v.get('byteOffset',0)+x.get('byteOffset',0))
 p=a(0).astype(float)*scale;p[:,1]*=-1;return p,a(2).reshape(-1,3)[:,[0,2,1]]
# Original actual two 60T source category components only for evaluation
# crossing with other original source physical layers.
fi=np.flatnonzero(Part==5);F=I[fi];ids=np.unique(F);_,iv=np.unique(np.rint(raw['P'][ids]*1e7).astype(np.int64),axis=0,return_inverse=True);L=dict(zip(ids,iv));W=np.array([[L[q]for q in t0]for t0 in F]);C=defaultdict(list)
for j,t0 in enumerate(W):
 for q in t0:C[q].append(j)
left=set(range(len(F)));G=[]
while left:
 todo=[left.pop()];g=[]
 while todo:
  j=todo.pop();g.append(j)
  for q in W[j]:
   for k in C[q]:
    if k in left:left.remove(k);todo.append(k)
 if len(g)==60:G.append(fi[g])
assert len(G)==2
G=sorted(G,key=lambda g:P[I[g]].mean(1)[:,0].mean());exc=np.concatenate(G);other=I[(Part<=6)&~np.isin(np.arange(len(I)),exc)]
names=['world_x_negative','world_x_positive'];truth=[]
for q in hv:
 a=q['yaw_deg'];b=q['elevation_deg'];row=[]
 for label in names:
  f=q['instances'][label]['observation_mask'];dep=q['instances'][label]['evaluation_only_depth_id']
  # Agent receipt paths relative to isolation root; accept only explicit
  # eval-only paths, and verify content hashes and actual source support.
  def resolve(x):
   t=Study/x['path'];assert t.is_file()and sha(t)==x['sha256'];return t
  rs=resolve(f);ds=resolve(dep);assert 'held' in str(rs)and 'held' in str(ds)
  m=np.array(Image.open(rs).convert('L'))>127;z0=np.load(ds);z=np.asarray(z0['depth'],float)*scale
  assert np.array_equal(m,np.isfinite(z))and np.array_equal(m,z0['triangle_id']>=0)
  row.append({'m':m,'depth':z})
 truth.append({'yaw':a,'pitch':b,'instances':row})
def gate(p,t):
 E=defaultdict(list)
 for f in t:
  for a,b in zip(f,np.roll(f,-1)):E[tuple(sorted((a,b)))].append((a,b))
 deg=defaultdict(list)
 for a,b in [k for k,v in E.items()if len(v)==1]:deg[a].append(b);deg[b].append(a)
 left=set(deg);loops=0
 while left:
  todo=[left.pop()];loops+=1
  while todo:
   for q in deg[todo.pop()]:
    if q in left:left.remove(q);todo.append(q)
 n=np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]])
 return {'vertices':len(p),'triangles':len(t),'frontNonFacingTriangles':int((n[:,2]<=0).sum()),'orphans':len(p)-len(np.unique(t)),'boundaryLoops':loops,'boundaryNonDegree2':sum(len(v)!=2 for v in deg.values()),'sameWinding':sum(len(v)==2 and v[0]==v[1]for v in E.values()),'nonmanifold':sum(len(v)>2 for v in E.values()),'strictSelf':len(exact(p/scale,t,np.ones(len(t),bool))),'minAreaM2':float(np.linalg.norm(n,axis=1).min()/2/scale**2),'strictOtherOriginalFaceLayers':len(cross_exact(p/scale,t,P/scale,other))}
def evaluate_eye(p,t,r,k,j):
 a=r['yaw'];b=r['pitch'];gt=r['instances'][k]['m'];zgt=r['instances'][k]['depth'];z=zrender(p,t,a,b);pr=np.isfinite(z);inter=pr&gt;union=pr|gt
 y,x=np.nonzero(gt);ids=np.random.default_rng(987+j*2+k).choice(len(x),min(len(x),256),replace=False);x=x[ids];y=y[ids]
 M,d=basis(a,b);q=(x+.5-320)[:,None]*M[0,:3]+(y+.5-320)[:,None]*M[1,:3]+zgt[y,x,None]*d
 near=vtkImplicitPolyDataDistance();near.SetInput(polydata(p,t));dd=np.array([abs(near.EvaluateFunction(v))/scale*1000 for v in q]);err=(z[inter]-zgt[inter])/scale*1000
 return {'side':k,'yaw':a,'pitch':b,'actualPixels':int(gt.sum()),'candidatePixels':int(pr.sum()),'commonPixels':int(inter.sum()),'maskIoU':float(inter.sum()/union.sum())if union.any()else None,'trueCoverage':float(inter.sum()/gt.sum())if gt.any()else None,'commonDepthMAEMm':float(np.mean(abs(err)))if len(err)else None,'commonDepthBiasMm':float(err.mean())if len(err)else None,'nearestVisibleMeanMm':float(dd.mean())if len(dd)else None},dd
def summarize(rows,dist):
 rear=[q for q in rows if abs(q['yaw'])>90];N=sum(q['actualPixels']for q in rear);c=sum(q['commonPixels']for q in rear)
 allN=sum(q['actualPixels']for q in rows);allC=sum(q['commonPixels']for q in rows)
 return {'macro':{k:(float(np.mean(v))if(v:=[q[k]for q in rows if q[k]is not None])else None)for k in ['maskIoU','trueCoverage','commonDepthMAEMm','commonDepthBiasMm']},
  'allTruePixelWeightedCoverage':float(allC/allN),'rearTruePixels':N,'rearCommonPixels':c,'rearPredictedPixels':sum(q['candidatePixels']for q in rear),'rearTruePixelWeightedRecall':float(c/N)if N else None,
  'rearTrueMacroRecall':float(np.mean([q['trueCoverage']for q in rear if q['trueCoverage']is not None]))if N else None,
  'rearDepthMAEMm':float(np.mean(d))if(d:=[q['commonDepthMAEMm']for q in rear if q['commonDepthMAEMm']is not None])else None,
  'emptyActualViews':sum(q['actualPixels']==0 for q in rows),'emptyActualFalsePositivePixels':sum(q['candidatePixels']for q in rows if q['actualPixels']==0),
  'directedTrueVisibleNearestMm':{'n':len(dist),'mean':float(np.mean(dist)),'p95':float(np.quantile(dist,.95))},'rows':rows}
# Previous reconstructed four successful neighboring experimental layers,
# separate supplementary gate in addition to known actual original neighbors.
otherNew=[read(D/f'optical-visible-plane-coarse-{i}.glb')for i in [0,1]]+[read(D/f'crease-scene-curved-{i}.glb')for i in [0,1]]
out={'scope':'Actual independent fresh held source 10 camera masks/depth generated only after immutable four component candidate freeze. Both methods same 7 training masks/topology/5 parameters/optimization proposals. Independent isolated ground truth evaluation and actual original neighbor strict crossings postfit only. No candidate change or source 3D export.','jointFreezeSHA':sha(fp),'freshHeldReceiptSHA':sha(hp),'freshHeldCameraAngles':angles,'sourceOriginalOtherLayerStrict':[len(cross_exact(P/scale,I[g],P/scale,other))for g in G],'models':{}}
for name in ['front-domain','wrapped-domain']:
 parts=[];rows=[];dist=[];gates=[]
 for i in [0,1]:
  f=D/f'iris-multiaxis-{i}-{name}.glb';q=fixed['candidates'][str(i)][name];assert sha(f)==q['actualGLBSha']
  p,t=read(f);assert np.array_equal(t,q['faces'])and np.max(abs(p-q['xyz']))<1e-6;parts.append((p,t))
  g=gate(p,t);g['strictWithPriorFourReconstructedLayers']=[len(cross_exact(p/scale,t,w/scale,ft))for w,ft in otherNew]
  gates.append(g)
 for j,r in enumerate(truth):
  for i,(p,t)in enumerate(parts):row,d=evaluate_eye(p,t,r,i,j);rows.append(row);dist.extend(d)
 out['models'][name]={'geometry':gates,'mutualStrict':len(cross_exact(parts[0][0]/scale,parts[0][1],parts[1][0]/scale,parts[1][1])),'held':summarize(rows,dist)}
 print(name,out['models'][name]['geometry'],{k:v for k,v in out['models'][name]['held'].items()if k!='rows'},flush=True)
A=out['models']['front-domain'];B=out['models']['wrapped-domain'];delta=(B['held']['rearTruePixelWeightedRecall']-A['held']['rearTruePixelWeightedRecall'])*100;rat=B['held']['directedTrueVisibleNearestMm']['mean']/A['held']['directedTrueVisibleNearestMm']['mean'];p0=all(q['strictOtherOriginalFaceLayers']==0 and q['strictSelf']==0 for q in B['geometry'])and B['mutualStrict']==0
out['preregisteredDecision']={'rearCoverageGainPercentagePoints':delta,'overallNearestErrorRatio':rat,'noNewStrictOriginalOtherLayers':p0,'allThreeGatesPassed':bool(delta>=20 and rat<=1.1 and p0)}
f=D/'private-iris-multiaxis-held-results.json';f.write_text(json.dumps(out,indent=2,allow_nan=False));print('receipt',sha(f),out['preregisteredDecision'],flush=True)
