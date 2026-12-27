"""Private iris-base-only 2D shape-family test. Exact candidate mesh row
supports, not source correspondence or source true depth. Actual held
views and original neighboring surfaces used only when candidate frozen.
"""
from pathlib import Path
import os
import sys,json,hashlib
import numpy as np
from PIL import Image
from scipy.optimize import least_squares
from collections import Counter,defaultdict
from isolated_optical_design import boundary_mesh, intervals, fit_depth
D=Path(__file__).parent;Base=Path(os.environ['ANIMAKER_Q2_TRUTH']);R=Base/'isolated_iris60_private'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
rp=R/'camera-receipt.json';rec=json.loads(rp.read_text());assert sha(rp)=='303f8d56db05e5a2388a2fd24885ceacd40c3852e642e65265976d452e5c7b59'
E=[-90,-45,45,90];meta={int(q['yaw_deg']):q for q in rec['views']['fit']}
heldRoster=[(q['yaw_deg'],q['elevation_deg'])for q in rec['views']['held_evaluation_only']];assert not set((a,0)for a in [0,*E])&set(heldRoster)
O={}
for a in [0,*E]:
 for label,q in meta[a]['instances'].items():
  f=q['observation_mask'];assert sha(R/f['path'])==f['sha256'];O.setdefault(label,{})[a]=np.array(Image.open(R/f['path']).convert('L'))>127
names=sorted(O,key=lambda k:np.where(O[k][0])[1].mean());assert len(names)==2
zprior=json.loads((D/'dense-track-prefit-frozen.json').read_text())['genericInitialZPx']
def xy_basis(xy,c,r,cap):
 u,v=((np.asarray(xy)-c)/r).T;W=[np.ones_like(u),u,v]
 if cap:
  # Fixed ellipsoid parameter radius relative to observed front bbox.
  # Source-domain graph cap can represent only this shallow region—not
  # unobserved backside/overhang. Signed sag fitted; no hidden GT prior.
  f=1-(u*u+v*v)/2.25
  if np.min(f)<=0:raise ValueError('cap domain extends beyond fixed ellipse radius')
  W.append(np.sqrt(f)-np.sqrt(1-1/2.25))
 return np.stack(W,axis=-1)
def row_segments(p,t,y,feature):
 # Actual triangulated XY graph, horizontal plane y. The two exact edge
 # intersection endpoints inherit the candidate triangle's interpolated
 # depth basis, not the ideal analytic curve between triangles.
 seg=[]
 for f in t:
  q=p[f];cross=[]
  for a,b in zip(f,np.roll(f,-1)):
   ya,yb=p[a,1],p[b,1]
   if not min(ya,yb)<=y<max(ya,yb):continue
   u=(y-ya)/(yb-ya);x=(1-u)*p[a,0]+u*p[b,0];W=(1-u)*feature[a]+u*feature[b]
   cross.append((x,W))
  if len(cross)==2:
   A,B=sorted(cross,key=lambda k:k[0]);seg.append((A[0],B[0],A[1],B[1]))
  elif len(cross)!=0:raise ValueError('ambiguous candidate scanline intersection')
 return seg
def curve_rows(front,obs,p,t,c,r,cap):
 W=xy_basis(p,c,r,cap);yy=np.unique(np.nonzero(front)[0])[::2];rows=[];summary={}
 for a in E:
  n=empty=split=skip=0
  for y in yy:
   rr=intervals(obs[a][y])
   if not rr:empty+=1;continue
   if len(rr)!=1:split+=1;continue
   ss=row_segments(p,t,y+.5-320,W)
   if not ss:skip+=1;continue
   lo,hi=rr[0];X0,X1,B0,B1=zip(*ss)
   rows.append(dict(yaw=a,y=int(y),lo=float(lo)-320,hi=float(hi)-320,x0=np.array(X0),x1=np.array(X1),B0=np.array(B0),B1=np.array(B1)));n+=1
  summary[str(a)]={'sourceRows':len(yy),'matchedTargetNonemptyRows':n,'targetEmptyRows':empty,'targetSplitRows':split,'candidateMissingFrontScan':skip,'actualTargetPixels':int(obs[a].sum())}
 return rows,summary
def solve_support(p,t,front,obs,c,r,cap,initial):
 W=xy_basis(p,c,r,cap);K=W.shape[1]
 rows,summary=curve_rows(front,obs,p,t,c,r,cap);count=Counter(q['y']for q in rows)
 # Correlated same row across multiple camera frames, total row weight<=1.
 mass=np.array([1/count[q['y']]for q in rows]);sqrtw=np.sqrt(mass)
 reg=np.array([.03,.05,.05]+([.15]if cap else []))
 bounds=np.r_[240.,60.,60.,float(min(r))] if cap else np.array([240.,60.,60.])
 def measure(d,report=False):
  errs=[];pen=[];bad=0
  for q in rows:
   a=np.deg2rad(q['yaw']);ca=np.cos(a);sa=np.sin(a)
   x0=ca*q['x0']-sa*(zprior+q['B0']@d);x1=ca*q['x1']-sa*(zprior+q['B1']@d);delta=x1-x0
   visible=delta>1e-9
   if visible.any():lo=float(x0[visible].min());hi=float(x1[visible].max());p0=0.
   else:
    # No actual forward-facing candidate triangle at an observed target
    # row: collapsed span plus explicit visibility failure penalty. Never
    # use backfaces as if visible or treat empty source as a contour.
    lo=hi=float((np.min(np.r_[x0,x1])+np.max(np.r_[x0,x1]))/2)
    p0=float(max(0.,.05-np.max(delta)));bad+=1
   errs.extend([lo-q['lo'],hi-q['hi']]);pen.append(p0)
  e=np.array(errs);v=np.array(pen)
  if report:return dict(targetRowPairs=len(rows),sourceUniqueRows=len(count),noFrontFacingPredictions=bad,unweightedBoundaryMAEPx=float(np.mean(abs(e))),p95Px=float(np.quantile(abs(e),.95)))
  return np.r_[e*np.repeat(sqrtw,2),v*sqrtw,reg*d]
 if len(rows)<max(30,5*K) or len(set(q['yaw']for q in rows))<3:return None,{'rejected':'insufficient nonempty actual row support','views':summary}
 starts=[np.r_[initial,0.]if cap else initial.copy()]
 # Fixed signed sag initializations, purely numerical train-only restarts.
 if cap:
  for h in [-.25*min(r),.25*min(r)]:starts.append(np.r_[initial,h])
 results=[]
 for d in starts:
  sol=least_squares(measure,d,bounds=(-bounds,bounds),loss='soft_l1',f_scale=2.,max_nfev=160,x_scale='jac')
  if sol.success and np.isfinite(sol.x).all():results.append(sol)
 if not results:return None,{'rejected':'no converged shape','views':summary}
 best=min(results,key=lambda x:x.cost)
 # Unregularized observation Jacobian numerical at fixed solution. Do
 # not count regularizer rows as data or treat active visibility changes
 # as evidence of stable geometric identifiability.
 A=best.jac[:-K];sv=np.linalg.svd(A,compute_uv=False);rank=int(np.linalg.matrix_rank(A));cond=float(sv[0]/sv[-1])if len(sv)>=K and sv[-1]>0 else None
 info=dict(parameters=K,actualTrainingViewRows=summary,rank=rank,approximateRobustObservationJacobianCondition=cond,trainCost=float(best.cost),candidateStarts=len(results),coefficientsPx=best.x.tolist(),**measure(best.x,True))
 if rank<K or cond is None or cond>1000 or info['noFrontFacingPredictions']>.10*len(rows):
  info['rejected']='unobservable shape or missing visible rows';return None,info
 return zprior+W@best.x,info
models={};reports={};meshes={}
for i,k in enumerate(names):
 front=O[k][0];p,t,meshrec=boundary_mesh(front);meshes[i]=(p,t)
 yy,xx=np.nonzero(front);center=np.array([(xx.min()+xx.max()+1)/2,(yy.min()+yy.max()+1)/2])-320;radii=np.array([(xx.max()-xx.min()+1)/2,(yy.max()-yy.min()+1)/2])
 init,irep,_,_=fit_depth(front,O[k],[-45,45],'plane',zprior)
 if init is None:init=np.zeros(3)
 reports[i]={'frontMesh':meshrec,'sourceObservationLabel':k,'planeInitOnly45':irep,'centerPx':center.tolist(),'radiiPx':radii.tolist(),'capFixedEllipseRadius':1.5,'capSagCoefficientAbsMaxPx':float(min(radii))}
 models[i]={'flat':np.full(len(p),zprior)}
 for model,cap in [('plane-support',False),('ellipsoid-cap-support',True)]:
  z,report=solve_support(p,t,front,O[k],center,radii,cap,init)
  reports[i][model]=report
  if z is not None:models[i][model]=z
 print(i,reports[i],flush=True)
freeze={'scope':'Actual independent isolated source iris base true 2D masks only, no GT mesh/depth or held. Same primary5 train; actual candidate triangle scanline support matched to true isolated rows, front cull respected. Plane3 vs signed shallow ellipsoid graph cap4 same front topology. Numerical restarts picked only on same robust train objective. Candidate cannot infer unseen rear geometry; all actual held rear masks retained and evaluated.','sourceCameraReceiptSHA':sha(rp),'reports':reports,
'candidates':{name:[dict(frontXY=meshes[i][0].tolist(),faces=meshes[i][1].tolist(),z=models[i][name].tolist())for i in [0,1]]for name in ['flat','plane-support','ellipsoid-cap-support']if all(name in models[i]for i in [0,1])}}
fp=D/'iris-support-prefit.json';fp.write_text(json.dumps(freeze,indent=2,allow_nan=False));frozenSHA=sha(fp);print('FROZEN',frozenSHA,flush=True)
# Actual held source geometry only after freeze.
src=Path(__file__).with_name('visible_hull.py').read_text().split('# Validate raster and camera')[0]
exec(src,globals());isoRoot=Base/'isolated_iris60_private'
# Original source actual part5 largest components: known geometric category
# for scene evaluation ONLY (no fit dependency). Same isolated source split.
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
orig=receipt['groups']['held_yaw']['face_bare']+receipt['groups']['held_elevation']['face_bare']
views=[]
for q in rec['views']['held_evaluation_only']:
 a=q['yaw_deg'];b=q['elevation_deg'];gt=[];depth=[]
 for k in names:
  f=q['instances'][k]['observation_mask'];dep=q['instances'][k]['evaluation_only_depth_id'];assert sha(isoRoot/f['path'])==f['sha256']and sha(isoRoot/dep['path'])==dep['sha256']
  m=np.array(Image.open(isoRoot/f['path']).convert('L'))>127;z=np.asarray(np.load(isoRoot/dep['path'])['depth'],float)*scale
  assert np.array_equal(np.isfinite(z),m);gt.append(m);depth.append(z)
 oo=next(x for x in orig if x['yaw_deg']==a and x['elevation_deg']==b);truth=load(oo);idp=np.load(Base/oo['files']['visible']['path'])['triangle_id'];sceneMask=np.isin(idp,exc);oc=zrender(P,other,a,b)
 views.append(dict(yaw=a,pitch=b,m=gt,depth=depth,sceneMask=sceneMask,sceneDepth=truth['depth'],occlusion=oc))
def compare(p,t,gt,zgt,oc,a,b):
 z=zrender(p,t,a,b);pr=np.isfinite(z)&(~np.isfinite(oc)|(z>oc+1e-5));common=pr&gt;union=pr|gt
 y,x=np.nonzero(gt);ids=np.random.default_rng(552).choice(len(x),min(len(x),256),replace=False);x=x[ids];y=y[ids];M,d=basis(a,b)
 q=(x+.5-320)[:,None]*M[0,:3]+(y+.5-320)[:,None]*M[1,:3]+zgt[y,x,None]*d;near=vtkImplicitPolyDataDistance();near.SetInput(polydata(p,t))
 dist=np.array([abs(near.EvaluateFunction(v))/scale*1000 for v in q]);err=(z[common]-zgt[common])/scale*1000
 return dict(yaw=a,pitch=b,actualPixels=int(gt.sum()),candidatePixels=int(pr.sum()),maskIoU=float(common.sum()/union.sum())if union.any()else None,trueCoverage=float(common.sum()/gt.sum())if gt.any()else None,commonDepthMAEMm=float(np.mean(abs(err)))if len(err)else None),dist
def summarize(rows,d):
 return {'summary':{k:(float(np.mean(v))if(v:=[q[k]for q in rows if q[k]is not None])else None)for k in ['maskIoU','trueCoverage','commonDepthMAEMm']},'actualEmptyViews':sum(not q['actualPixels']for q in rows),'actualEmptyFalsePositivePixels':sum(q['candidatePixels']for q in rows if not q['actualPixels']),'directedActualVisibleNearestMm':dict(n=len(d),mean=float(np.mean(d)),p95=float(np.quantile(d,.95))),'rows':rows}
# The rejected plane coefficients were already in the immutable training
# receipt. Evaluate that exact failed shape solely as a visible diagnostic,
# not a promoted candidate; no refit or threshold change.
diagnostic=dict(freeze['candidates'])
if 'plane-support' not in diagnostic:
 failed=[]
 for i,k in enumerate(names):
  p,t=meshes[i];v=freeze['reports'][i];q=v['plane-support']
  if 'coefficientsPx' not in q:break
  z=zprior+xy_basis(p,np.array(v['centerPx']),np.array(v['radiiPx']),False)@np.array(q['coefficientsPx'])
  failed.append(dict(frontXY=p.tolist(),faces=t.tolist(),z=z.tolist()))
 if len(failed)==2:diagnostic['plane-support-rejected']=failed
results={}
for model,entries in diagnostic.items():
 ps=[];ts=[];individual=[]
 for i,q in enumerate(entries):
  p,t,h=glb_roundtrip(D/f'iris-{model}-{i}.glb',np.c_[q['frontXY'],q['z']],np.array(q['faces']),scale);ps.append(p);ts.append(t);individual.append(dict(sha=h,geometry=topology(p,t)))
 p=np.vstack(ps);t=np.vstack([ts[0],ts[1]+len(ps[0])]);ri=[];rs=[];di=[];ds=[]
 for v in views:
  a=v['yaw'];b=v['pitch']
  for i in [0,1]:
   x,y=compare(ps[i],ts[i],v['m'][i],v['depth'][i],np.full((640,640),np.nan),a,b);x['side']=i;ri.append(x);di.extend(y)
  x,y=compare(p,t,v['sceneMask'],v['sceneDepth'],v['occlusion'],a,b);rs.append(x);ds.extend(y)
 results[model]={'status':'training reject, diagnostic only'if model.endswith('-rejected')else 'frozen study candidate','parts':individual,'heldIsolated':summarize(ri,di),'heldScene':summarize(rs,ds)}
 print(model,results[model]['heldIsolated']['summary'],results[model]['heldIsolated']['directedActualVisibleNearestMm'],results[model]['heldScene']['summary'],results[model]['heldScene']['directedActualVisibleNearestMm'],flush=True)
out={'scope':freeze['scope']+' Actual held ordinary scene natural occlusion through original other components is scored separately. No original other components included in export.','prefitSHA':frozenSHA,'fits':reports,'models':results}
f=D/'private-iris-support-results.json';f.write_text(json.dumps(out,indent=2,allow_nan=False));print('receipt',sha(f),flush=True)
