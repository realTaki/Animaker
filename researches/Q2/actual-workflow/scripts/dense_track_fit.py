"""Private, fixed HJT known geometry tracking experiment (no source mesh in fit).

Before evaluation: direct 45/90deg LK with same broad flat projection prior
as earlier, chained 5–10deg LK, and chained component-identity-aware LK.
Endpoints only enter fit. No new features or relaunch after failed track.
Identity-aware uses visible EyeStar raster component centroids, no mesh IDs.
Evaluate correspondence truth only AFTER all tracking/solves are frozen.
No held view read before that point. No game geometry distributed.
"""
from pathlib import Path
import os
import sys,json,hashlib,time,ast
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from scipy.spatial import Delaunay
from scipy.optimize import linear_sum_assignment
from collections import defaultdict
sys.path.insert(0,os.environ['ANIMAKER_Q2_REPO'])
from base.fit.rest_handles import fit_handle_system
import cv2
D=Path(__file__).parent
R=Path(os.environ['ANIMAKER_Q2_TRUTH'])
rp=R/'dense_face_bare_chain/dense-camera-receipt.json'
dr=json.loads(rp.read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(rp)=='8ac9c27019535d6c41e26d583bed3bed41b38bcd71fc132509663b9eb0901516'
meta={r['yaw_deg']:r for r in dr['views']}
assert len(meta)==35 and all(v['elevation_deg']==0 for v in meta.values())
assert not (set((a,0)for a in meta)&set(map(tuple,dr['excluded_true_holdout'])))
END=[-90,-45,45,90]
# Frozen matching and fitting thresholds; no posthoc selection on oracle.
thresholds=dict(localFBPx=1.5,fromFrontYPx=2.5,componentAreaMin=8,
   componentMaxStepPxPer5deg=30.,componentAssignmentMarginPx=6.,
   frontAndTargetIdentityCenterDistancePx=80.,identityNearestMarginPx=12.,
   minFitRows=30,minFitNonzeroEndpointGroups=3,maxControlCondition=1e3,
   posthocTrueVisibleDepthTolerancePx=2.5,posthocCorrectMatchPx=3)
obs={}
for a,v in meta.items():
 files=v['observation_files']
 for f in files.values():assert sha(R/f['file'])==f['sha256']
 g=np.array(Image.open(R/files['rgb']['file']).convert('L'))
 m=np.array(Image.open(R/files['mask']['file']).convert('L'))>127
 l=np.array(Image.open(R/files['semantic_label']['file']))
 assert l.shape==g.shape==m.shape==(640,640) and np.array_equal(l>0,m)
 obs[a]={'gray':g,'sem':l}
G0=obs[0]['gray'];sourceMask=(obs[0]['sem']==2).astype(np.uint8)*255
features=cv2.goodFeaturesToTrack(G0,maxCorners=220,qualityLevel=.008,minDistance=5,mask=sourceMask,blockSize=7)
P0=cv2.cornerSubPix(G0,features,(3,3),(-1,-1),(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,25,.02))
# Reuse exactly the previous chart geometry procedure, but extract only its
# pure function so no GT geometry, depth, or held image is loaded yet.
m=sourceMask>0;mask=nd.binary_fill_holes(nd.binary_closing(m,iterations=1))
lab,n=nd.label(mask,np.ones((3,3),bool));cnt=np.bincount(lab.ravel());cnt[0]=0;mask=lab==np.argmax(cnt)
bbox=np.r_[np.where(mask)[1].min(),np.where(mask)[0].min(),np.where(mask)[1].max(),np.where(mask)[0].max()]
chs=Path(__file__).with_name('chart_hypothesis.py').read_text()
func=next(q for q in ast.parse(chs).body if isinstance(q,ast.FunctionDef)and q.name=='make_chart')
exec(compile(ast.Module(body=[func],type_ignores=[]),'<pure chart>', 'exec'),globals())
xy,F,tri,valid,lookup,chartmeta=make_chart(16);n=len(xy)
z0=float((bbox[2]-bbox[0])/2)
p=P0[:,0,:].astype(float)+.5-320;si=tri.find_simplex(p);good=si>=0;good[good]&=valid[si[good]]
P0=P0[good];p=p[good];si=si[good]
T=tri.transform[si];bc=np.einsum('nij,nj->ni',T[:,:2,:],p-T[:,2,:]);bc=np.c_[bc,1-bc.sum(1)];ix=lookup[tri.simplices[si]]
N=len(P0);assert N==88
def centers(sem):
 l,k=nd.label(sem==4,np.ones((3,3),bool));c=np.bincount(l.ravel())
 inds=[i for i in range(1,k+1) if c[i]>=thresholds['componentAreaMin']]
 # All observed views have at most two qualifying components. Otherwise
 # refuse to silently pick an arbitrary third identity.
 assert len(inds)<=2
 return np.array([nd.center_of_mass(l>0,l,i)[::-1]for i in inds]).reshape(-1,2)
c0=centers(obs[0]['sem']);c0=c0[np.argsort(c0[:,0])];assert len(c0)==2
def identity(q,cs):
 # Missing identity has infinite distance. Ambiguous front/target rows
 # are excluded, not assigned by the eventual true 3D match.
 d=np.full((len(q),2),np.inf)
 for i,c in enumerate(cs):
  if np.isfinite(c).all():d[:,i]=np.linalg.norm(q-c,axis=1)
 i=np.argmin(d,axis=1);j=1-i;best=d[np.arange(len(q)),i];other=d[np.arange(len(q)),j]
 ok=best<=thresholds['frontAndTargetIdentityCenterDistancePx'];sep=np.full(len(q),False)
 sep[ok]=other[ok]-best[ok]>=thresholds['identityNearestMarginPx']
 return np.where(ok&sep,i,-1)
id0=identity(P0[:,0],c0)
args=dict(winSize=(31,31),maxLevel=3,criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,40,.03))
def flow(a,b,q,ini=None):
 src,dst=obs[a]['gray'],obs[b]['gray']
 if ini is None: dest,s0,_=cv2.calcOpticalFlowPyrLK(src,dst,q,None,**args)
 else:dest,s0,_=cv2.calcOpticalFlowPyrLK(src,dst,q,ini.copy(),**args,flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
 if dest is None:return q.copy(),np.zeros(len(q),bool),np.full(len(q),np.inf)
 if ini is None:back,s1,_=cv2.calcOpticalFlowPyrLK(dst,src,dest,None,**args)
 else:back,s1,_=cv2.calcOpticalFlowPyrLK(dst,src,dest,q.copy(),**args,flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
 if back is None:return dest,np.zeros(len(q),bool),np.full(len(q),np.inf)
 flags=s0.ravel().astype(bool)&s1.ravel().astype(bool)&np.isfinite(dest[:,0]).all(1)&np.isfinite(back[:,0]).all(1)
 fb=np.linalg.norm(back[:,0]-q[:,0],axis=1)
 return dest,flags,fb
def initial_projection(a):
 t=np.deg2rad(a);ini=P0.copy();ini[:,0,0]=320+p[:,0]*np.cos(t)-z0*np.sin(t)-.5
 return ini
def tests(a,dest,flags,fb,ii):
 q=dest[:,0];good=np.zeros(len(q),bool)
 ij=np.zeros(q.shape,int);finite=np.isfinite(q).all(1);ij[finite]=np.rint(q[finite]).astype(int)
 ok=finite&(ij[:,0]>=0)&(ij[:,0]<640)&(ij[:,1]>=0)&(ij[:,1]<640)
 good[ok]=obs[a]['sem'][ij[ok,1],ij[ok,0]]==2
 yp=np.abs(q[:,1]-P0[ii,0,1])
 f=flags&(fb<=thresholds['localFBPx']);y=f&(yp<=thresholds['fromFrontYPx'])
 return y&good,dict(LKStatus=int(flags.sum()),FBPass=int(f.sum()),YPass=int(y.sum()),semanticPass=int((y&good).sum()))
def rows(a,ii,dest,fb):
 return [dict(yaw=a,feature=int(k),xy=dest[j,0].astype(float)+.5,FB=float(fb[j]))for j,k in enumerate(ii)]
records={k:{}for k in ['direct','chain','chainIdentity']};counts={k:[]for k in records}
for a in END:
 dest,s,fb=flow(0,a,P0,initial_projection(a));ok,g=tests(a,dest,s,fb,np.arange(N))
 records['direct'][a]=rows(a,np.flatnonzero(ok),dest[ok],fb[ok])
 counts['direct'].append(dict(yaw=a,input=N,retained=int(ok.sum()),**g))
# Track observed raster components as an independent identity cue. A missing
# identity is retired forever. Do NOT infer which eye from hidden source mesh.
centerTrace={'0':c0.tolist()}
for sign in [-1,1]:
 aa=sorted((q for q in meta if q*sign>0),key=abs)
 ii=np.arange(N);q=P0.copy();worst=np.zeros(N)
 iiI=np.flatnonzero(id0>=0);qI=P0[iiI].copy();worstI=np.zeros(len(iiI))
 oldC=c0.copy();vel=np.zeros_like(c0);prev=0
 for a in aa:
  gap=abs(a-prev)/5.;newC=np.full((2,2),np.nan);Cs=centers(obs[a]['sem'])
  alive=np.flatnonzero(np.isfinite(oldC).all(1))
  if len(alive)and len(Cs):
   pred=oldC[alive]+vel[alive]*gap;cost=np.linalg.norm(pred[:,None]-Cs[None,:],axis=2)
   ig,jg=linear_sum_assignment(cost)
   for i,j in zip(ig,jg):
    oldid=alive[i];c=Cs[j];alternate=np.r_[np.delete(cost[i],j),np.delete(cost[:,j],i)]
    unambiguous=not len(alternate)or min(alternate)>=cost[i,j]+thresholds['componentAssignmentMarginPx']
    if unambiguous and np.linalg.norm(c-oldC[oldid])<=thresholds['componentMaxStepPxPer5deg']*gap:newC[oldid]=c
  if np.isfinite(newC).all()and newC[0,0]>=newC[1,0]:newC[:]=np.nan
  vel=(newC-oldC)/gap;oldC=newC;centerTrace[str(a)]=[v.tolist()if np.isfinite(v).all()else None for v in newC]
  for label in ['chain','chainIdentity']:
   if label=='chain':ids,qq,ww=ii,q,worst
   else:ids,qq,ww=iiI,qI,worstI
   before=len(ids)
   if before:
    dest,s,fb=flow(prev,a,qq);ok,g=tests(a,dest,s,fb,ids)
    if label=='chainIdentity':
     targetid=identity(dest[:,0],newC);ok&=(targetid==id0[ids])
    ww=np.maximum(ww,fb)
    retained=ids[ok];dest=dest[ok];ww=ww[ok]
    records[label][a]=rows(a,retained,dest,ww)
   else:retained=ids;dest=qq;g=dict(LKStatus=0,FBPass=0,YPass=0,semanticPass=0);records[label][a]=[]
   counts[label].append(dict(yaw=a,fromYaw=prev,input=before,retained=len(retained),**g))
   if label=='chain':ii,q,worst=retained,dest,ww
   else:iiI,qI,worstI=retained,dest,ww
  prev=a
print('observed endpoints',[(k,[(a,len(v.get(a,[])))for a in END])for k,v in records.items()],flush=True)
# Same fixed endpoint-only RBF fitter for all 3 variants; no depth or held.
def fit(obsrows):
 solver=[];z=None
 for nx,ny in [(4,3),(3,2)]:
  lo=xy.min(0);hi=xy.max(0);cx=np.linspace(lo[0],hi[0],nx);cy=np.linspace(lo[1],hi[1],ny)
  C=np.array([(a,b)for b in cy for a in cx]);sig=(hi-lo)/np.array([nx-1,ny-1])
  W=np.exp(-.5*np.sum(((xy[:,None]-C[None,:])/sig)**2,axis=-1));W/=W.sum(1)[:,None]
  A=[];target=[];os=[];ww=[]
  for r in obsrows:
   k=r['feature'];t=np.deg2rad(r['yaw']);wb=bc[k]@W[ix[k]];a=-np.sin(t)*wb
   u=r['xy'][0]-320-p[k,0]*np.cos(t)+z0*np.sin(t);w=1/(1+(r['FB']/1.5)**2)
   A.append(a*np.sqrt(w));target.append(u);ww.append(w);os.append(dict(jacobian=a[None,:],delta=[u],confidence=w))
  A=np.asarray(A);sv=np.linalg.svd(A,compute_uv=False)if len(A)else np.array([]);K=nx*ny
  rank=int(np.linalg.matrix_rank(A))if len(A)else 0;cond=float(sv[0]/sv[-1])if len(sv)>=K and sv[-1]>0 else None
  Reg=[]
  for y in range(ny):
   for x in range(nx):
    for a,b in [(x+1,y),(x,y+1)]:
     if a>=nx or b>=ny:continue
     g=np.zeros(K);g[y*nx+x]=.25;g[b*nx+a]=-.25;Reg.append(g)
  Reg=np.r_[np.eye(K)*.08,np.array(Reg)]
  out=dict(controls=K,rank=rank,condition=cond,nObservations=len(A),distinctAngles=len(set(r['yaw']for r in obsrows)))
  if len(A)<thresholds['minFitRows']or out['distinctAngles']<thresholds['minFitNonzeroEndpointGroups']:
   out['rejected']='too few retained endpoint correspondences';solver.append(out);break
  try:d=fit_handle_system(os,lower=np.full(K,-z0),upper=np.full(K,240-z0),regularizer=Reg,pixel_transition=3.,max_condition=thresholds['maxControlCondition'])
  except ValueError as e:out['rejected']=str(e);solver.append(out);continue
  z=z0+W@d;out['controlDeltaPx']=d.tolist();out['fit2DMADPx']=float(np.mean(abs(A@d-np.array(target)*np.sqrt(ww))));solver.append(out);break
 return solver,z
solves={};zresults={}
for label,r in records.items():
 ss,zz=fit([o for a in END for o in r.get(a,[])])
 solves[label]=ss;zresults[label]=zz
# Save immutable pre-evaluation match data and candidate depth, then access
# oracle source depth/held geometry explicitly. This is a separate phase.
frozen={'sourceCameraReceiptSHA':sha(rp),'frozenThresholds':thresholds,'sourceFeatures':N,'frontEyeIdentityCounts':[int((id0==i).sum())for i in [-1,0,1]],'genericInitialZPx':z0,'observedCenterTrace':centerTrace,'counts':counts,'solvers':solves,
 'sourceXY':(P0[:,0]+.5).astype(float).tolist(),
 'allTracks':{k:{str(a):[{**r,'xy':r['xy'].tolist()}for r in rows0]for a,rows0 in va.items()}for k,va in records.items()},'candidateZ':{k:None if v is None else v.tolist()for k,v in zresults.items()}}
fr=D/'dense-track-prefit-frozen.json';fr.write_text(json.dumps(frozen,indent=2));frozenSHA=sha(fr)
# Oracle phase only.
gt={}
for a,v in meta.items():
 f=v['evaluation_only'];path=R/f['file'];assert sha(path)==f['sha256']
 data=np.load(path);gt[a]=np.asarray(data['depth'],float)*dr['scale']
 assert np.array_equal(np.isfinite(gt[a]),obs[a]['sem']>0)
srcxy=P0[:,0].astype(float)+.5;srcij=np.floor(srcxy).astype(int)
srcz=gt[0][srcij[:,1],srcij[:,0]]
# Pixel-center discrepancy small, intentionally same oracle evaluation
# convention as prior direct script. The observed point x/y is subpixel,
# depth sampled from containing pixel.
assert np.isfinite(srcz).all()
def measure(r):
 a=r['yaw'];i=r['feature'];t=np.deg2rad(a);X,Y=p[i];Z=srcz[i]
 pred=np.array([320+X*np.cos(t)-Z*np.sin(t),320+Y]);z=X*np.sin(t)+Z*np.cos(t)
 u,v=np.floor(pred).astype(int);visible=0<=u<640 and 0<=v<640 and obs[a]['sem'][v,u]==2 and np.isfinite(gt[a][v,u]) and abs(gt[a][v,u]-z)<thresholds['posthocTrueVisibleDepthTolerancePx']
 return {'yaw':a,'feature':i,'errorPx':float(np.linalg.norm(r['xy']-pred)),'signedXErrorPx':float(r['xy'][0]-pred[0]),'actuallyVisible':bool(visible)}
def stats(a):
 x=np.array([r['errorPx']for r in a])
 return dict(n=len(x),mean=float(x.mean()),median=float(np.median(x)),p95=float(np.quantile(x,.95)),within3px=int((x<=3).sum()))if len(x)else dict(n=0)
def measures(r):
 q=[measure(x)for x in r];v=[x for x in q if x['actuallyVisible']]
 return {'all':stats(q),'trueVisibleSubset':stats(v),'fractionActuallyVisible':len(v)/len(q)if q else None,'matches':q}
ev={k:{str(a):measures(r)for a,r in v.items()}for k,v in records.items()}
endpoint={k:measures([r for a in END for r in v.get(a,[])])for k,v in records.items()}
commonAB={}
for a in END:
 b={r['feature']:r for r in records['chain'].get(a,[])};c={r['feature']:r for r in records['chainIdentity'].get(a,[])}
 ids=sorted(set(b)&set(c))
 commonAB[str(a)]={'nCommon':len(ids),'chain':measures([b[i]for i in ids]),'chainIdentity':measures([c[i]for i in ids])}
print('posthoc true endpoint check',[(k,v['all'],v['trueVisibleSubset'])for k,v in endpoint.items()],flush=True)
# Import actual source and held ONLY after prefit frozen and correspondence
# quality checked. Prefix also defines held evaluator; chart arrays above
# are preserved in a separate scope to avoid collisions with imports.
def evaluate_candidates():
 glob={'__file__':str(Path(__file__).with_name('chart_hypothesis.py')),'__name__':'__private_eval__'}
 exec(chs.split('for h in [16,8]:')[0],glob)
 assert np.array_equal(glob['make_chart'](16)[0],xy)
 out={}
 for name,z in zresults.items():
  if z is None:continue
  pp,tt,h=glob['glb_roundtrip'](D/('dense-'+name+'.glb'),np.c_[xy,z],F,glob['scale'])
  out[name]={'sha':h,'geometry':glob['topology'](pp,tt),'held':glob['eval_patch'](pp,tt)}
  print(name,out[name]['geometry'],out[name]['held']['summary'],out[name]['held']['visibleGTNearestMm'],flush=True)
 return out
models=evaluate_candidates() if any(z is not None for z in zresults.values())else {}
out={'scope':'Private fixed actual HJT RGB+visible semantic benchmark. 35 exact yaw observations, no held angles loaded or used until after all tracks/shape solves written to the prefit receipt. Direct endpoint LK with flat projected initial guess vs chained 5–10deg LK with no relaunch vs chained observable side-identity continuity. Real semantic labels are oracle rendered category cues, not a demonstrated RGB segmentation method. Component labels use only visible raster locations. Fit uses endpoint correspondence observations only and the same 205V chart topology; true source depths used post-fit exclusively. Held source parts act as known fixed evaluation occluders only. No complete skull claim, no generic image-gen/video claim.',
 'preEvaluationFrozenSHA':frozenSHA,'sourceCameraReceiptSHA':sha(rp),'thresholds':thresholds,'sourceFeatures':N,'counts':counts,'solver':solves,'endpointPostfitOracle':endpoint,'commonIdentityTracksEndpoint':commonAB,'stepPostfitOracle':ev,'models':models}
(D/'private-dense-correspondence-results.json').write_text(json.dumps(out,indent=2))
print('receipt',sha(D/'private-dense-correspondence-results.json'),flush=True)
