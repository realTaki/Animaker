"""Independent 2D semantic seam inverse fit on one private HJT exercise.

No source meshes, source depth, or held views accessible until curve matches
and all fixed-topology candidates are frozen. Oracle segmentation labels are
observations; RGB segmentation itself is not solved. No game asset release.

Hypothesis: actual Face_Eye/Face visible material seam provides more spatial
coverage and stronger identity than sparse LK. Limitation: true source patch
surface has unobservable internal depth and view-occluded boundaries. Compare
same training curves with broad 6/12 controls and compact anatomical 12-area
hat basis. All candidates share original triangulated front chart, same
generic convex (not GT-derived) initialization, same robust objective,
visibility, angular registration and conditioning guards.
"""
from pathlib import Path
import os
import sys,json,hashlib,ast,time
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from scipy.spatial import Delaunay
from scipy.optimize import linear_sum_assignment
from collections import defaultdict
sys.path.insert(0,os.environ['ANIMAKER_Q2_REPO'])
from base.fit.rest_handles import fit_handle_system
import cv2
D=Path(__file__).parent;R=Path(os.environ['ANIMAKER_Q2_TRUTH'])
drp=R/'dense_face_bare_chain/dense-camera-receipt.json';dr=json.loads(drp.read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(drp)=='8ac9c27019535d6c41e26d583bed3bed41b38bcd71fc132509663b9eb0901516'
END=[-90,-45,45,90];meta={x['yaw_deg']:x for x in dr['views']}
assert not set((a,0)for a in [0,*END])&set(map(tuple,dr['excluded_true_holdout']))
# Previously matched identity trace is from RGB+actual raster category masks,
# not source P/I or depth. Use only its observable centroid positions.
prev=json.loads((D/'dense-track-prefit-frozen.json').read_text())
assert prev['sourceCameraReceiptSHA']==sha(drp)
centers={a:np.array([v if v is not None else [np.nan,np.nan]for v in prev['observedCenterTrace'][str(a)]],float) for a in [0,*END]}
sem={}
for a in [0,*END]:
 f=meta[a]['observation_files']['semantic_label'];assert sha(R/f['file'])==f['sha256']
 sem[a]=np.array(Image.open(R/f['file']))
 assert sem[a].shape==(640,640)
sourceMask=sem[0]==2;mask=nd.binary_fill_holes(nd.binary_closing(sourceMask,iterations=1))
lab,n=nd.label(mask,np.ones((3,3),bool));cnt=np.bincount(lab.ravel());cnt[0]=0;mask=lab==np.argmax(cnt)
bbox=np.r_[np.where(mask)[1].min(),np.where(mask)[0].min(),np.where(mask)[1].max(),np.where(mask)[0].max()]
chs=Path(__file__).with_name('chart_hypothesis.py').read_text()
fc=next(q for q in ast.parse(chs).body if isinstance(q,ast.FunctionDef)and q.name=='make_chart')
exec(compile(ast.Module(body=[fc],type_ignores=[]),'<pure chart>', 'exec'),globals())
xy,F,tri,valid,lookup,chartmeta=make_chart(16);assert len(xy)==205 and len(F)==321
# Generic fixed prior from ONLY 2D mask extent. A shallow convex prior is
# needed for side-facing candidates; a perfectly planar chart has zero
# projected side-view area. No reference Z values used.
lo,hi=xy.min(0),xy.max(0);span=hi-lo;mid=(lo+hi)/2
z0=float(span[0]/2)
zbase=z0-.2*span[0]*((xy[:,0]-mid[0])/(span[0]/2))**2
# Fixed observation protocol: true 2/1 adjacent edge only, stride 4px, no
# reference silhouette/eye overlay edge as equivalent material seam.
rowYs=np.arange(int(bbox[1])+1,int(bbox[3]),4)
thresholds=dict(rowStridePx=4,sourceSeamNeighbourPx=5,centralIdentityHalfBandPx=6,
 maxPairDistancePx=65,faceVisibilityNormalCosMin=1e-4,selfOcclusionDepthTolerancePx=1.0,
 minRows=40,minAngleGroups=3,maxCondition=1000,iterations=6,robustTransitionPx=3,
 minSupportRetainedFraction=.90,hypothesis='held semantic curve fit should improve baseline; complete interior 3D may remain unknown')
def group(a,x):
 c=centers[a];visible=np.isfinite(c[:,0])
 if visible.all():
  cut=c[:,0].mean()
  if abs(x-cut)<=thresholds['centralIdentityHalfBandPx']:return 2
  return 0 if x<cut else 1
 return int(np.flatnonzero(visible)[0])if visible.any()else -1
# Boundary edges from actual independent chart topology.
ed=defaultdict(list)
for t,ids in enumerate(F):
 for u,v in zip(ids,np.roll(ids,-1)):ed[tuple(sorted((int(u),int(v))))].append(t)
side=[(u,v,a[0])for (u,v),a in ed.items()if len(a)==1]
samples=[]
for y in rowYs:
 h=y+.5-320;hits=[]
 for u,v,t in side:
  x1,y1=xy[u];x2,y2=xy[v]
  if not (min(y1,y2)<=h<max(y1,y2)):continue
  w=(h-y1)/(y2-y1);x=x1+(x2-x1)*w
  hits.append((x,u,v,t,w))
 hits.sort()
 if len(hits)%2:raise ValueError('nonclosed scanline in front chart')
 for j,(x,u,v,t,w) in enumerate(hits):
  X=x+320;sg=1 if j%2==0 else -1;ix=int(np.floor(X));dd=thresholds['sourceSeamNeighbourPx']
  local=sem[0][y,max(0,ix-dd):min(640,ix+dd+1)]
  # actual seam part2 to Face part1 must exist near projected chart border;
  # don't use a silhouette, brow, EyeStar or glint occlusion boundary.
  if not ((local[:-1]==1)&(local[1:]==2)).any() and sg==1:continue
  if not ((local[:-1]==2)&(local[1:]==1)).any() and sg==-1:continue
  g=group(0,X);samples.append(dict(y=int(y),xy=[x,h],vid=[u,v],w=[1-w,w],tri=int(t),orientation=sg,identity=g,id=len(samples)))
# target true semantic junction edges, at actual pixel boundary.
targets={}
for a in END:
 r=[]
 for y in rowYs:
  l=sem[a][y]
  for x in np.flatnonzero(((l[:-1]==1)&(l[1:]==2))|((l[:-1]==2)&(l[1:]==1)))+1:
   orientation=1 if l[x-1]==1 else -1
   r.append(dict(y=int(y),x=int(x),orientation=orientation,identity=group(a,x),id=len(r)))
 targets[a]=r
print('source seam samples',len(samples),'by identity',[(i,sum(r['identity']==i for r in samples))for i in [0,1,2]],'target seam',[(a,len(v))for a,v in targets.items()],flush=True)
V=np.array([s['vid']for s in samples]);B=np.array([s['w']for s in samples]);sample_xy=np.array([s['xy']for s in samples]);sample_tri=np.array([s['tri']for s in samples])
def projected_visibility(z,a):
 t=np.deg2rad(a);ca,sa=np.cos(t),np.sin(t)
 P=np.c_[xy,z];q=np.c_[xy[:,0]*ca-z*sa,xy[:,1]];depth=xy[:,0]*sa+z*ca
 sx=(q[V]*B[:,:,None]).sum(1);sd=(depth[V]*B).sum(1)
 n=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]])
 nz=n@np.array([sa,0.,ca]);facing=(nz>thresholds['faceVisibilityNormalCosMin']*np.linalg.norm(n,axis=1))
 # true candidate z-buffer on boundary points: vectorized orthographic
 # ray / projected candidate triangle intersection. Only own mesh used.
 A=q[F[:,0]];u=q[F[:,1]]-A;v=q[F[:,2]]-A
 den=u[:,0]*v[:,1]-u[:,1]*v[:,0];good=facing&(abs(den)>1.e-8)
 A=A[good];u=u[good];v=v[good];den=den[good];T=F[good]
 if not len(T):return sx[:,0]+320,np.full(len(samples),False)
 w=sx[:,None,:]-A[None,:,:]
 L=(w[:,:,0]*v[None,:,1]-w[:,:,1]*v[None,:,0])/den
 M=(u[None,:,0]*w[:,:,1]-u[None,:,1]*w[:,:,0])/den
 inside=(L>=-1e-6)&(M>=-1e-6)&(L+M<=1+1e-6)
 dep=depth[T[:,0]]+L*(depth[T[:,1]]-depth[T[:,0]])+M*(depth[T[:,2]]-depth[T[:,0]])
 db=np.where(inside,dep,-np.inf).max(1)
 ok=facing[sample_tri]&(sd>=db-thresholds['selfOcclusionDepthTolerancePx'])
 return sx[:,0]+320,ok
def associations(z):
 rows=[];summary={}
 for a in END:
  xp,visible=projected_visibility(z,a);seen=np.isfinite(centers[a][:,0])
  S=defaultdict(list);T=defaultdict(list)
  for i,s in enumerate(samples):
   if not visible[i]:continue
   g=s['identity']
   # central bridge or far eye unknown after corresponding component
   # vanishes. Don't claim that target absence constrains it.
   if g==2 and not seen.all():continue
   if g in (0,1)and not seen[g]:continue
   S[(s['y'],s['orientation'],g)].append(i)
  for t in targets[a]:T[(t['y'],t['orientation'],t['identity'])].append(t)
  ns=nt=nm=0
  for key,ii in S.items():
   tt=T.get(key,[])
   if not tt:continue
   ns+=len(ii);nt+=len(tt);dd=np.abs(xp[ii,None]-np.array([t['x']for t in tt])[None,:])
   # one-to-one minimum geometric cost within fixed epipolar row/key.
   # This is symmetric cardinality matching, so neither one target nor
   # one source edge can be reused to collapse another edge.
   q,k=linear_sum_assignment(dd)
   for i,j in zip(q,k):
    if dd[i,j]>thresholds['maxPairDistancePx']:continue
    s=samples[ii[i]];t=tt[j];nm+=1
    rows.append(dict(yaw=a,source=s['id'],target=t['id'],targetX=t['x'],residual=float(xp[s['id']]-t['x']),identity=s['identity']))
  summary[a]={'ownVisibleBoundaryPoints':int(visible.sum()),'eligibleSourceOnActualTargetRows':ns,'eligibleTargetOnSourceRows':nt,'matched':nm,'allTargetSeamPoints':len(targets[a])}
 return rows,summary
initialRows,initialSummary=associations(zbase)
print('initial shape matched',len(initialRows),initialSummary,flush=True)
# All variants fit same registered semantic rows and fixed geometry. One
# source sample total confidence <=1 across correlated observations.
def broad(nx,ny):
 C=np.array([(a,b)for b in np.linspace(lo[1],hi[1],ny)for a in np.linspace(lo[0],hi[0],nx)])
 sd=span/np.array([nx-1,ny-1])
 W=np.exp(-.5*np.sum(((xy[:,None]-C[None,:])/sd)**2,axis=-1));return W/W.sum(1)[:,None]
def hats(q,stations):
 h=np.zeros((len(q),len(stations)))
 for k,v in enumerate(q):
  if v<=stations[0]:h[k,0]=1
  elif v>=stations[-1]:h[k,-1]=1
  else:
   i=np.searchsorted(stations,v)-1;w=(v-stations[i])/(stations[i+1]-stations[i]);h[k,i]=1-w;h[k,i+1]=w
 return h
def semantic():
 # 3 local anatomical zones left peri-eye, central bridge, right peri-eye;
 # 4 y-stations from actual 2D chart range, independent linear control
 # partition. Not invisible true 3D source or handcrafted game geometry.
 cx=np.r_[centers[0][0,0],centers[0][:,0].mean(),centers[0][1,0]]-320
 cy=np.linspace(lo[1],hi[1],4)
 a=hats(xy[:,0],cx);b=hats(xy[:,1],cy)
 return (b[:,:,None]*a[:,None,:]).reshape(len(xy),-1)
def reg(nx,ny):
 K=nx*ny;d=[]
 for j in range(ny):
  for i in range(nx):
   for a,b in [(i+1,j),(i,j+1)]:
    if a<nx and b<ny:
     g=np.zeros(K);g[j*nx+i]=.25;g[b*nx+a]=-.25;d.append(g)
 return np.r_[np.eye(K)*.08,np.array(d)]
def describe(z):
 rows,ss=associations(z)
 q=np.array([abs(r['residual'])for r in rows])
 init={(q['yaw'],q['source'],q['target']):q for q in initialRows};now={(q['yaw'],q['source'],q['target']):q for q in rows}
 common=set(init)&set(now)
 return {'nRows':len(rows),'meanAbsPx':float(q.mean())if len(q)else None,'p95Px':float(np.quantile(q,.95))if len(q)else None,'perView':ss,'commonStablePairs':len(common),'commonBeforePx':float(np.mean([abs(init[q]['residual'])for q in common]))if common else None,'commonAfterPx':float(np.mean([abs(now[q]['residual'])for q in common]))if common else None}
def solve(name,W,nx,ny):
 K=nx*ny;Wsam=(W[V]*B[:,:,None]).sum(1)
 assert np.allclose(W.sum(1),1)and np.all(W>=0)
 z=zbase.copy();R=reg(nx,ny);out=[];previous=np.zeros(K)
 for i in range(thresholds['iterations']):
  rows,summary=associations(z)
  C=defaultdict(int)
  for r in rows:C[r['source']]+=1
  O=[];A=[]
  for r in rows:
   j=r['source'];a=np.deg2rad(r['yaw']);base=(zbase[V[j]]*B[j]).sum()
   t=r['targetX']-320-sample_xy[j,0]*np.cos(a)+base*np.sin(a);J=-np.sin(a)*Wsam[j]
   w=1/C[j]
   O.append(dict(jacobian=J[None,:],delta=[t],confidence=w));A.append(J*np.sqrt(w))
  A=np.asarray(A);sv=np.linalg.svd(A,compute_uv=False) if len(A)else []
  rank=int(np.linalg.matrix_rank(A))if len(A)else 0
  cond=float(sv[0]/sv[-1])if len(sv)>=K and sv[-1]>0 else None
  info=dict(iteration=i,rows=len(rows),rank=rank,condition=cond,confidenceMass=float(len(C)),actualUsableAngles=len(set(r['yaw']for r in rows)),visible=summary)
  if len(rows)<thresholds['minRows']or info['actualUsableAngles']<thresholds['minAngleGroups']:
   info['rejected']='insufficient true semantic curve rows';out.append(info);return None,out
  try:d=fit_handle_system(O,lower=np.full(K,-zbase.min()),upper=np.full(K,240-zbase.max()),regularizer=R,pixel_transition=thresholds['robustTransitionPx'],max_condition=thresholds['maxCondition'])
  except ValueError as e:info['rejected']=str(e);out.append(info);return None,out
  # Fixed damping rather than choosing over held. Keep local geometry as
  # one chart (graph in x/y), no view-dependent fitting.
  step=.65 if i<4 else .85
  ds=(1-step)*previous+step*d;z=zbase+W@ds;info['maxControlStepPx']=float(np.max(abs(ds-previous)));info['newFit']=describe(z);out.append(info)
  print(name,i,'rank',rank,'cond',cond,'rows',len(rows),'after',info['newFit']['nRows'],info['newFit']['meanAbsPx'],flush=True)
  previous=ds
  if info['maxControlStepPx']<.05:break
 info=describe(z)
 if info['nRows']<thresholds['minSupportRetainedFraction']*len(initialRows):
  out.append({'rejected':'lost too much initial visible semantic support','final':info})
  return None,out
 return z,out
variants={'curve-prior':zbase};solvers={}
for name,W,nx,ny in [('global6',broad(3,2),3,2),('global12',broad(4,3),4,3),('regional12',semantic(),3,4)]:
 z,out=solve('curve-'+name,W,nx,ny);solvers[name]=out
 if z is not None:variants['curve-'+name]=z
# Actual topology and observation inputs frozen before any private GT/held.
frozen={'sourceCameraReceiptSHA':sha(drp),'thresholds':thresholds,'charts':chartmeta,'sourceCurveSamples':samples,'targetCurveSamples':targets,'sourceMaskBBox':bbox.tolist(),'initialPrior':{'z0':z0,'convexSagAtSidePx':.2*span[0]},'initialFit':describe(zbase),'solverSteps':solvers,
 'candidateZ':{k:z.tolist()for k,z in variants.items()},'finalTraining':{k:describe(z)for k,z in variants.items()}}
fp=D/'semantic-curve-prefit-frozen.json';fp.write_text(json.dumps(frozen,indent=2));print('prefit SHA',sha(fp),flush=True)
# Held/3D evaluator only after all candidates are frozen.
glob={'__file__':str(Path(__file__).with_name('chart_hypothesis.py')),'__name__':'__private_eval__'}
exec(chs.split('for h in [16,8]:')[0],glob);assert np.array_equal(glob['make_chart'](16)[0],xy)
outputs={}
for name,z in variants.items():
 pp,tt,h=glob['glb_roundtrip'](D/(name+'.glb'),np.c_[xy,z],F,glob['scale'])
 outputs[name]={'sha':h,'topology':glob['topology'](pp,tt),'held':glob['eval_patch'](pp,tt)}
 print(name,outputs[name]['held']['summary'],outputs[name]['held']['visibleGTNearestMm'],flush=True)
report={'scope':'Private actual HJT semantic oracle 2D (not semantic estimation from raw RGB). No GT depth or source mesh in fitting, only real registered visible 2/1 boundaries and observable EyeStar semantic-component identity. Source chart independently triangulated from front mask, no reused source geometry. Actual own candidate triangle visibility and one-to-one curve matching inside fixed row/side/orientation; missing or ambiguous curves are unobserved, never target absence. Region controls may not be sufficiently observable; regularization cannot manufacture data. All candidate geometry fixed prior to held true 3D evaluation; GT surrounding original components for held occlusion scoring only. No complete face/head likeness claim.', 'sourcePrefitSHA':sha(fp),'thresholds':thresholds,'initialFit':frozen['initialFit'],'finalTraining':frozen['finalTraining'],'solverSteps':solvers,'models':outputs}
out=D/'private-semantic-curve-results.json';out.write_text(json.dumps(report,indent=2));print('receipt',sha(out),flush=True)
