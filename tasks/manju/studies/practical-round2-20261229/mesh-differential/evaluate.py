"""Actual frozen native candidate evaluation; same source gauge/held roster and real geometric edge identity."""
from pathlib import Path
import sys,json,time
import numpy as np
from scipy.ndimage import binary_erosion,distance_transform_edt
from collections import defaultdict
D=Path(__file__).parent;B=D.parent;S=B/'prior-assisted';sys.path.insert(0,str(S));import anatomical_fit as prev
from posed_glb import PosedGLB,join
from render_views import raster
T0=time.monotonic();sha=prev.sha;src=np.load(prev.ACQ);obs=prev.OBS;V=prev.A;A=PosedGLB(S/'candidate-prior-assisted.glb');C=PosedGLB(D/'candidate-mesh-differential.glb');OLD=prev.OLD;assert sha(D/'candidate-mesh-differential.glb')==json.loads((D/'candidate-freeze.json').read_text())['candidateSHA256'];models={'oldPrior':OLD,'V5':V,'analytic':A,'meshDifferential':C}

def render(m,f):
 pp=[p for p in m.parts()if not p.name.startswith(('hair.','new-hair.'))];p,F,o=join(pp);pr=prev.camera(f)(p);pr[:,:2]+=prev.shift;hit,_,_=raster(pr,F,prev.size,np.array([not p.two_sided for p in pp])[o]);return hit>=0

def met(s,m):
 a=s^binary_erosion(s);b=m^binary_erosion(m);return {'iou':float((s&m).sum()/(s|m).sum()),'meanSymmetricContourRawPx':float(.5*(distance_transform_edt(~a)[b].mean()+distance_transform_edt(~b)[a].mean()))}
rows=[];scores=[];temple=[];held=set(obs['historicalRegressionFrames']);arms=('V5','analytic','meshDifferential')
for o in obs['observed']:
 f=o['frame'];split='historical-regression' if f in held else'fit';r={k:prev.scene(models[k],f,False)for k in arms}
 for name in prev.names:
  if name not in o:continue
  a={'frame':f,'split':split,'part':name,'sourceBBox':o[name]}
  for k in arms:
   u=r[k][name];a[k]={'actualVisibleBBox':u['bbox'],'actualVisiblePixels':u['count'],'bboxMAEPx':None if u['bbox']is None else float(np.mean(abs(np.asarray(u['bbox'])-o[name])))}
  rows.append(a)
 s=src['mask'][int(np.flatnonzero(src['frames']==f)[0])];a={'frame':f,'yawApprox':float(prev.YAW[f]),'split':split};tt={'frame':f}
 for k,m in models.items():
  b=render(m,f);a[k]=met(s[:prev.top+520],b[:prev.top+520]);rr=[]
  if f in held:
   for y in range(280,376):
    u=np.flatnonzero(s[y]);v=np.flatnonzero(b[y]);
    if len(u) and len(v):rr.append([float(v[0]-u[0]),float(v[-1]-u[-1])])
   tt[k]={'validRows':len(rr),'MAEPx':float(np.abs(rr).mean())}
 scores.append(a)
 if f in held:temple.append(tt)

def ag(rows,key):
 q=[r[key]['bboxMAEPx']for r in rows];return None if any(v is None for v in q)else float(np.mean(q))
regions={}
for split in ('fit','historical-regression'):
 regions[split]={}
 for part in ('eye','ear'):
  q=[r for r in rows if r['part'].startswith(part)and r['split']==split];mean={k:ag(q,k)for k in arms};base=mean['V5'];regions[split][part]={'N':len(q),'MAEPx':mean,'meshGainPct':None if mean['meshDifferential']is None or base is None else (base-mean['meshDifferential'])/base*100}
means={s:{k:{n:float(np.mean([r[k][n]for r in scores if r['split']==s]))for n in ('iou','meanSymmetricContourRawPx')}for k in models}for s in ('fit','historical-regression')};h=means['historical-regression'];r=regions['historical-regression'];sourceGates={'heldEyeGainGe15':r['eye']['meshGainPct'] is not None and r['eye']['meshGainPct']>=15,'heldEarGainGe15':r['ear']['meshGainPct'] is not None and r['ear']['meshGainPct']>=15,'heldWholeContourIncreaseLEPoint3':h['meshDifferential']['meanSymmetricContourRawPx']<=h['V5']['meanSymmetricContourRawPx']+.3,'heldWholeIoUDropLE1pp':h['meshDifferential']['iou']>=h['V5']['iou']-.01}
# Same actual physical vertex/face identity on native rest and six original MORPH endpoints; not synthetic poses.
name='new-head.craniofacial-skin/0';basePr=next(pr for _,_,n,pr in V.surfaces()if n==name);baseP=V.array(basePr['attributes']['POSITION']);P,idx,ii=np.unique(baseP,axis=0,return_index=True,return_inverse=True);ii=ii.reshape(-1);I=V.array(basePr['indices']).reshape(-1,3);F=ii[I];E=defaultdict(list)
for j,t in enumerate(F):
 for i,k in zip(t,np.roll(t,-1)):E[tuple(sorted((int(i),int(k))))].append(j)
adj=np.array([v for v in E.values()if len(v)==2]);assert len(adj)==2818

def read(m):
 pr=next(pr for _,_,n,pr in m.surfaces()if n==name);assert np.array_equal(m.array(pr['indices']).reshape(-1,3),I);p=m.array(pr['attributes']['POSITION']);ps=np.stack([p]+[p+m.array(v['POSITION'])for v in pr['targets']]);assert np.max(abs(ps[:,idx][:,ii]-ps))<1e-7;return ps[:,idx]

def norm(q):
 t=q[F];v=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);a=np.linalg.norm(v,axis=1);return v/a[:,None],a

def angle(n):return np.degrees(np.arccos(np.clip((n[adj[:,0]]*n[adj[:,1]]).sum(1),-1,1)))
shape={k:read(models[k])for k in arms};ge=[]
for i,(p0,pA,pC)in enumerate(zip(shape['V5'],shape['analytic'],shape['meshDifferential'])):
 n0,d0=norm(p0);a0=angle(n0);row={'nativeEndpoint':i,'baselineP95Deg':float(np.quantile(a0,.95))}
 for k,p in [('analytic',pA),('meshDifferential',pC)]:
  N,a=norm(p);an=angle(N);ch=(an-a0);moved=np.linalg.norm(p-p0,axis=1)>.00005;scope=moved[F[adj]].any(axis=(1,2));lim=np.minimum(180,np.maximum(a0+5,30));row[k]={'physicalSameSharedEdgeCount':len(adj),'actualMovedVertexCount':int(moved.sum()),'allEdgeP95Deg':float(np.quantile(an,.95)),'changedIncidentEdgeCount':int(scope.sum()),'baselineChangedIncidentP95Deg':float(np.quantile(a0[scope],.95))if scope.any()else None,'candidateChangedIncidentP95Deg':float(np.quantile(an[scope],.95))if scope.any()else None,'newAbove30Deg':int(((a0<=30)&(an>30)).sum()),'newAbove45Deg':int(((a0<=45)&(an>45)).sum()),'increaseGT15Deg':int((ch>15).sum()),'actualMaximumIncreaseDeg':float(ch.max()),'actualGeometricEdgeBoundExcessMaxDeg':float((an-lim).max()),'minActualOriginalFaceNormalDot':float((N*n0).sum(1).min()),'newDegenerate':int((a<1e-12).sum()),'minDoubleAreaRatio':float((a/d0).min())}
 ge.append(row)
# Float32 readback errors << .01 deg for regular edges; exact physical readback threshold scope disclosed.
sourceGates['actualRestAndNativeEndpointsNormalTurnConstraint']=all(x['meshDifferential']['actualGeometricEdgeBoundExcessMaxDeg']<=.01 and x['meshDifferential']['minActualOriginalFaceNormalDot']>=np.cos(np.pi/4)-1e-5 and x['meshDifferential']['newDegenerate']==0 for x in ge)
res={'candidateSHA256':sha(D/'candidate-mesh-differential.glb'),'sourceAcquisitionSHA256':sha(prev.ACQ),'sourceObservationSHA256':sha(S/'observations.json'),'actualRows':rows,'actualContourRows':scores,'actualAggregateBBox':regions,'actualAggregateContour':means,'actualTempleSourceRowSupport':temple,'actualMeanTempleSourceContourError':{k:float(np.mean([r[k]['MAEPx']for r in temple]))for k in models},'actualSameNativeEdgeGeometry':ge,'gates':sourceGates,'scope':'Actual frozen candidate P/I owner and source historic roster, no hidden source truth. All native rest and six actual original morph endpoints under exact same face/edge topology, same geometric normals not authored render normals. Raw Float32 constraint tolerance .01deg on native replay. Ear path safety/genuine observed goal partly abstained, no hair move. No held tune.','elapsedSeconds':time.monotonic()-T0};(D/'evaluation.json').write_text(json.dumps(res,indent=2)+'\n');print(json.dumps({'bbox':regions,'contour':means,'temple':res['actualMeanTempleSourceContourError'],'restAngles':ge[0],'gate':sourceGates,'seconds':res['elapsedSeconds']},indent=2))
