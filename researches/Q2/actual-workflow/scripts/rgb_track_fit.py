"""Training-visible RGB/semantic correspondences only; GT depth at eval."""
from pathlib import Path
import os
src=Path(__file__).with_name('chart_hypothesis.py').read_text().split('for h in [16,8]:')[0]
exec(src,globals())
sys.path.insert(0,os.environ['ANIMAKER_Q2_REPO'])
from base.fit.rest_handles import fit_handle_system
# Training camera/source images, actual grey source, known semantic component.
# Depth arrays happen to be available in training receipts but are not accessed
# for match initialization/acceptance, chart or fit, only the later evaluator.
trainmeta=receipt['groups']['fit_horizontal']['face_bare']
rowsmeta={q['yaw_deg']:q for q in trainmeta}
def gray(meta):return np.asarray(Image.open(R/meta['files']['image']['path']).convert('L'))
G0=gray(rowsmeta[0]);sourceMask=(front['part']==2).astype(np.uint8)*255
features=cv2.goodFeaturesToTrack(G0,maxCorners=220,qualityLevel=.008,minDistance=5,mask=sourceMask,blockSize=7)
xy,F,tri,good,lookup,chartmeta=make_chart(16);n=len(xy)
z0=float((bbox[2]-bbox[0])/2) # only 2D front projected mask width prior
P0=cv2.cornerSubPix(G0,features,(3,3),(-1,-1),(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,25,.02))
p=P0[:,0,:].astype(float)+.5-320
si=tri.find_simplex(p);ok=si>=0;ok[ok]&=good[si[ok]];P0=P0[ok];p=p[ok];si=si[ok]
T=tri.transform[si];bc=np.einsum('nij,nj->ni',T[:,:2,:],p-T[:,2,:]);bc=np.c_[bc,1-bc.sum(1)];ix=lookup[tri.simplices[si]]
matched=[];counts=[]
for r in train:
 a=float(r['yaw'])
 if a not in [-45,45,-90,90]:continue
 t=np.deg2rad(a);im=gray(rowsmeta[a]);init=P0.copy();init[:,0,0]=320+p[:,0]*np.cos(t)-z0*np.sin(t)-.5
 args=dict(winSize=(31,31),maxLevel=3,criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,40,.03),flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
 dest,s0,e0=cv2.calcOpticalFlowPyrLK(G0,im,P0,init,**args)
 if dest is None:counts.append(dict(yaw=a,features=len(P0),retained=0));continue
 back,s1,e1=cv2.calcOpticalFlowPyrLK(im,G0,dest,P0.copy(),**args)
 if back is None:counts.append(dict(yaw=a,features=len(P0),retained=0));continue
 q=dest[:,0];fb=np.linalg.norm(back[:,0]-P0[:,0],axis=1);deltaY=np.abs(q[:,1]-P0[:,0,1])
 ij=np.rint(q).astype(int);ok=(ij[:,0]>=0)&(ij[:,0]<640)&(ij[:,1]>=0)&(ij[:,1]<640);partValid=np.zeros(len(q),bool)
 partValid[ok]=r['part'][ij[ok,1],ij[ok,0]]==2
 flags=s0.ravel().astype(bool)&s1.ravel().astype(bool)&np.isfinite(q).all(1);goodmatch=flags&(fb<=1.5)&(deltaY<=2.5)&partValid
 counts.append(dict(yaw=a,features=len(P0),LKStatus=int(flags.sum()),FBPass=int((flags&(fb<=1.5)).sum()),YPass=int((flags&(fb<=1.5)&(deltaY<=2.5)).sum()),retained=int(goodmatch.sum())))
 for k in np.flatnonzero(goodmatch):
  matched.append(dict(yaw=a,feature=int(k),sourceXY=(P0[k,0]+.5).astype(float),destinationXY=(q[k]+.5).astype(float),x=float(p[k,0]),y=float(p[k,1]),indices=ix[k],bary=bc[k],FB=float(fb[k]),weight=float(1/(1+(fb[k]/1.5)**2))))
print('actual RGB tracks',counts,'total',len(matched),'generic flat h-depth',z0,flush=True)
def basis_ctrl(nx,ny):
 lo=xy.min(0);hi=xy.max(0);cx=np.linspace(lo[0],hi[0],nx);cy=np.linspace(lo[1],hi[1],ny)
 C=np.array([(a,b)for b in cy for a in cx]);sigma=(hi-lo)/np.array([nx-1,ny-1])
 W=np.exp(-.5*np.sum(((xy[:,None]-C[None,:])/sigma)**2,axis=-1));W/=W.sum(1)[:,None]
 return W
solver=[]
for nx,ny in [(4,3),(3,2)]:
 W=basis_ctrl(nx,ny);A=[];target=[];ob=[]
 for q in matched:
  t=np.deg2rad(q['yaw']);wbasis=q['bary']@W[q['indices']]
  a=-np.sin(t)*wbasis;u=q['destinationXY'][0]-320-q['x']*np.cos(t)+z0*np.sin(t)
  A.append(a*np.sqrt(q['weight']));target.append(u)
  ob.append(dict(jacobian=a[None,:],delta=[u],confidence=q['weight']))
 A=np.asarray(A);sv=np.linalg.svd(A,compute_uv=False)if len(A) else np.array([]);K=nx*ny
 rank=int(np.linalg.matrix_rank(A))if len(A)else 0;cond=float(sv[0]/sv[-1])if len(sv)>=K and sv[-1]>0 else None
 # Explicit fixed graph-difference regularizer on normalized source controls.
 R=[]
 for y in range(ny):
  for x in range(nx):
   for b in [(x+1,y),(x,y+1)]:
    if b[0]>=nx or b[1]>=ny:continue
    g=np.zeros(K);g[y*nx+x]=.25;g[b[1]*nx+b[0]]=-.25;R.append(g)
 R=np.r_[np.eye(K)*.08,np.asarray(R)]
 row=dict(controls=K,rank=rank,condition=cond,nObservations=len(A),distinctAngles=len(set(q['yaw']for q in matched)))
 if len(A)<30 or row['distinctAngles']<3:
  row['rejected']='too few independently retained actual RGB correspondences';solver.append(row);break
 try:d=fit_handle_system(ob,lower=np.full(K,-z0),upper=np.full(K,240-z0),regularizer=R,pixel_transition=3.,max_condition=1e3)
 except ValueError as e:row['rejected']=str(e);solver.append(row);continue
 z=z0+W@d;row['controlDeltaPx']=d.tolist();row['fit2DMADPx']=float(np.mean(abs(A@d-np.array(target)*np.sqrt([q['weight']for q in matched]))));solver.append(row);break
else:z=None
if not any('controlDeltaPx'in x for x in solver):z=None
# Oracle depth correspondence test ONLY now, after match fit has resolved.
# Reproject true front point and check actual target source visible same part.
oracleEval=[]
for q in matched:
 x,y=np.floor(q['sourceXY']).astype(int);sd=front['depth'][y,x]
 if not np.isfinite(sd):continue
 fr=next(r for r in train if r['yaw']==q['yaw']);mat,d=basis(q['yaw'],0)
 xyz=np.array([q['x'],q['y'],sd]);pred=project(xyz[None,:],mat)[0]
 ix0,iy0=np.floor(pred).astype(int);inside=0<=ix0<640 and 0<=iy0<640
 visible=bool(inside and fr['part'][iy0,ix0]==2 and np.isfinite(fr['depth'][iy0,ix0])and abs(fr['depth'][iy0,ix0]-xyz@d)<2.5)
 err=float(np.linalg.norm(q['destinationXY']-pred));oracleEval.append(dict(yaw=q['yaw'],errorPx=err,actuallyVisible=visible))
err=np.array([q['errorPx']for q in oracleEval]);vis=np.array([q['actuallyVisible']for q in oracleEval],bool)
def stats(r):return dict(n=len(r),mean=float(r.mean()),p95=float(np.quantile(r,.95)),within3px=float(np.mean(r<=3)))if len(r)else{}
diagnostics={'all':stats(err),'trueVisibleSubset':stats(err[vis]),'fractionActuallyVisible':float(vis.mean())if len(vis)else None}
print('solver',solver,'oracle diagnostic AFTER fit',diagnostics,flush=True)
out={'scope':'Only actual training RGB images and semantic part2 mask, known rigid calibration. Generic flat initialization is half of 2D front mask width, bounds normalized forward [0,240]px. LK forward/back, semantic identity, epipolar y, 12 then predeclared6 coarse RBF; no GT depth correspondence/object pose in fit. GT depth/true positions used only after solving to evaluate matches and 11 held source views with fixed known occluders.','conditions':counts,'sourceFeaturesBeforeTracking':len(P0),'genericInitialZPx':z0,'solver':solver,'oraclePostfitMatchCheck':diagnostics,'models':{}}
# Actual open candidate export and same real held evaluation as oracle chart.
for name,zz in [('rgb-no-depth-flat',np.full(n,z0)),('rgb-tracked-fit',z)]:
 if zz is None:continue
 p,t,h=glb_roundtrip(D/(name+'.glb'),np.c_[xy,zz],F,scale);v=eval_patch(p,t);out['models'][name]={'geometry':topology(p,t),'sha':h,'held':v};print(name,out['models'][name]['geometry'],v['summary'],v['visibleGTNearestMm'],flush=True)
(D/'private-rgb-correspondence-results.json').write_text(json.dumps(out,indent=2))
