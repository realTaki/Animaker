"""Private existing native e24 evidence only, no data capture/refit or mesh IO."""
import hashlib,json,sys,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np,cv2
D=Path(__file__).resolve().parents[2];sys.path.insert(0,str(D/'base/fit'))
from video_depth_measurements import adjacent_dis_pair,chain_visible_tracks,triangulate_ray_tracks,VisibleDepthSupport
import calibrated_measurements as bridge
import video_depth_measurements as impl
from calibrated_measurements import pixel_ray,projection_jacobian
E=Path(sys.argv[1]);U=Path(sys.argv[2]);OUT=Path(sys.argv[3]);W=E/'fit-input/work';cv2.setNumThreads(1)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb')as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
pack=json.load(open(E/'pack-receipt-private.json'));depth=json.load(open(E/'depth-receipt-private.json'))
expected={
 'frames.npy':pack['actual_frame_sha'],'masks.npy':pack['actual_mask_sha'],'flow.npy':depth['flow_sha'],
 'cam.npy':pack['known_camera_sha'],'cloud.npz':depth['cloud_sha'],'hair.npz':'90e4af7770910a500cb39e6b68d06055b4756829ccadb3a2b4903de2f8891ade'}
for n,h in expected.items():assert sha(W/n)==h,n
assert sha(E/'fit-input/config.json')==pack['known_camera_config_sha']
assert sha(E/'support-diagnostic-private.json')=='6159966797c9895cdb1c6f9c157851d88932a07251e2c92d1eb4fa6411fc99de'
assert sha(U/'scripts/depth.py')=='dc7b6979ee911f04eecdd49540fb3976d7c7b0f43e27b4068facccafb5a37033'
assert sha(U/'scripts/field.py')=='dadf60eb2fcf02c8407a7baee434fb1ba40035a1848e58c90c8815fb19bf0f67'
assert sha(bridge.__file__)=='a395bc63ed32189453a5fd61dfcd572fdc738da97a63d8bf91dd0c60592fec3c'
F=np.load(W/'frames.npy',mmap_mode='r');M=np.load(W/'masks.npy',mmap_mode='r')
FL=np.load(W/'flow.npy',mmap_mode='r');cloud=np.load(W/'cloud.npz')
cfg=json.load(open(E/'fit-input/config.json'));C=np.load(W/'cam.npy');SC=cfg['mmPerPixel']/1000
assert len(F)==192 and C[0]>0 and np.array_equal(C[1:],[0,255.5,255.5,0,0,0,0,0,0,0,0,0])
def camera(k):
 a=2*np.pi*k/192;rw=np.array([np.cos(a),0,-np.sin(a)]);f=np.array([np.sin(a),0,np.cos(a)])
 return SimpleNamespace(axes=np.stack([rw,[0,1,0],f]),target=np.zeros(3),distance=1/C[0],span=512*SC,size=(512,512))
def stat(x):
 a=np.asarray(x,float);return {'count':len(a),'mean':float(a.mean()),'p95':float(np.quantile(a,.95)),'max':float(a.max())}if len(a)else{'count':0}
time0=time.monotonic()
# Two fixed actual frames which are also e24 non-boundary measured starts.
pairs=[];starts=[48,96]
for k in starts:
 t=time.monotonic();a,b=adjacent_dis_pair(F[k],F[k+1],color_order='BGR')
 # Original source saves float16 memmap; compare like-for-like stored fields.
 e0=np.max(np.abs(a.astype(np.float16).astype(float)-FL[k,0].astype(float)));e1=np.max(np.abs(b.astype(np.float16).astype(float)-FL[k,1].astype(float)))
 row={'start':k,'forwardFloat16Exact':bool(np.array_equal(a.astype(np.float16),FL[k,0])),'backwardFloat16Exact':bool(np.array_equal(b.astype(np.float16),FL[k,1])),'forwardMaxAbsDeltaPx':float(e0),'backwardMaxAbsDeltaPx':float(e1),'wallSeconds':time.monotonic()-t}
 assert row['forwardFloat16Exact'] and row['backwardFloat16Exact'],row
 pairs.append(row)
rows=[]
for k in starts:
 t=time.monotonic();approved=list(range(k-9,k+10));mask={j:np.asarray(M[j])>0 for j in approved};flow={}
 for j in approved[:-1]:
  flow[(j,j+1)]=FL[j,0];flow[(j+1,j)]=FL[j,1]
 yy,xx=np.where(mask[k]);x0=np.stack([xx,yy],1)+.5
 tr=chain_visible_tracks(k,x0,[list(range(k+1,k+10)),list(range(k-1,k-10,-1))],flow,mask,approved_frames=approved)
 cams={j:camera(j)for j in approved};a=triangulate_ray_tracks(tr,cams)
 # Prior accepted point registry is not used by the candidate function.
 ref=cloud['k']==k;old_xy=cloud['q'][ref];old_pos=cloud['P'][ref];olderr=cloud['e'][ref]
 idx={tuple(p):j for j,p in enumerate(old_xy)};newxy=np.rint(x0[a['accepted']]-.5).astype(int)
 ids={tuple(p):j for j,p in enumerate(newxy)};common=sorted(set(idx)&set(ids))
 oi=np.array([idx[s]for s in common],int);ni=np.array([ids[s]for s in common],int)
 v=a['xyz'][a['accepted']];ae=a['mean_reprojection_px'][a['accepted']]
 PN=(v[ni].astype(np.float32)-old_pos[oi]);delta=np.linalg.norm(PN,axis=1);re=abs(ae[ni].astype(np.float32)-olderr[oi])
 row={'start':k,'initial':len(x0),'priorAccepted':int(ref.sum()),'newAccepted':int(a['accepted'].sum()),'matchingAccepted':len(common),'priorOnly':len(idx)-len(common),'newOnly':len(ids)-len(common),'positionDeltaM':stat(delta),'meanReprojDeltaPx':stat(re),'maximumNominalSigmaM':float(np.nanmax(a['nominal_xyz_sigma_m'])),'actualRays':stat(a['ray_count'][a['accepted']]),'actualAngle':stat(a['acute_angle_deg'][a['accepted']]),'actualCondition':stat(a['ray_condition'][a['accepted']]),'meanReproj':stat(ae),'maxUsedError':float(np.nanmax(a['max_reprojection_px'][a['accepted']])),'reasonCounts':{str(z):int((a['reason']==z).sum())for z in np.unique(a['reason'])},'wallSeconds':time.monotonic()-t}
 # Identical visible membership and e24 near-angle geometry expected here,
 # tolerate FP camera formula differences only under 2um/2e-5px.
 assert row['matchingAccepted']==row['priorAccepted']==row['newAccepted'],row
 assert row['positionDeltaM']['max']<2e-6 and row['meanReprojDeltaPx']['max']<2e-5,row
 rows.append(row)
# Exact first/second original rail support diagnostics from existing native
# observation-derived cleaned cloud, fixed k=48 and allowed temporal window.
k=48;z=np.load(W/'hair.npz')
allowed=[j for j in range(192)if abs((j-k+96)%192-96)<=15]
support=VisibleDepthSupport(z['P'],z['k'],camera(k),allowed_source_frames=allowed)
qfiles=['A-first-support-private.npz','B-second-support-private.npz'];qa=[]
for name in qfiles:
 p=np.load(E/name);qa.append((p['q'],p['counts']))
Q=np.vstack([p[0]for p in qa]);expected_counts=np.concatenate([p[1]for p in qa])
b=support.query(Q+.5)
assert np.array_equal(b['raw_count'],expected_counts)
# Independent literal upstream pre-smoothing calculation with actual cloud
# positions and calibrated projection (no candidate fitting). Compare depth.
keep=np.isin(z['k'],allowed);P=z['P'][keep];c=camera(k);o0=c.target+c.distance*c.axes[2];v=P-o0;dd=-(v@c.axes[2]);focal=c.distance/SC
xy=np.stack([255.5+focal*(v@c.axes[0])/dd,255.5-focal*(v@c.axes[1])/dd],1)
from scipy.spatial import cKDTree
depth0=np.full(len(Q),np.nan)
for i,l in enumerate(cKDTree(xy).query_ball_point(Q,3.)):
 if len(l)>=5:
  d=np.sort(dd[l]);depth0[i]=np.median(d[d<d[int(len(d)*.12)]+.012])
assert np.array_equal(np.isfinite(depth0),b['accepted'])
de=np.abs(depth0[b['accepted']]-b['camera_axis_depth_m'][b['accepted']]);assert np.max(de)<1e-11
reprojection=projection_jacobian(c,b['xyz'][b['accepted']])[0];pxerr=np.max(abs(reprojection-(Q[b['accepted']]+.5)))
assert pxerr<1e-9 and np.isnan(b['xyz'][~b['accepted']]).all()
lift={'frame':k,'approvedObservedFrames':len(allowed),'sourceCloudWindowPoints':support.source_count,'queryCounts':[30,30],
 'supportedCounts':[int(b['accepted'][:30].sum()),int(b['accepted'][30:].sum())],
 'all60RawCountsExact':True,'allSupportedDepthsExactTolerance':1e-11,'depthMaxAbsDifferenceM':float(np.max(de)),
 'maxBackprojectPixelDifference':float(pxerr),'unsupportedXYZAllMissing':True,
 'foregroundSourceDiversity':stat(b['foreground_source_frames'][b['accepted']]),
 'foregroundDepthSpreadM':stat(b['foreground_depth_spread_m'][b['accepted']]),
 'scope':'Observed ray-cloud depth support, no truth/hidden geometry; no smoothing of missing.'}
assert lift['supportedCounts']==[16,17]
result={'scope':'Bounded reusable CPU operator replay from exact existing actual private Miku source-qualified e24 non-held observations; no complete trial rerun, no shape or geometry truth, no new native image capture.','sourceLicense':'Original source native model retained private; no asset, image, true source mesh or derived coordinates in this receipt. Upstream source MIT-0 exact pin.', 'sourceInputSHA':expected,'externalBridgeSHA':sha(bridge.__file__),'upstreamCommit':'ee88a21d40c3ab304bf0fdc4224425c26cc5086f','implementationSHA':sha(impl.__file__),'cv2':cv2.__version__,'pairReplay':pairs,'rayTrackReplay':rows,'visibleDepthLiftReplay':lift,'elapsedSeconds':time.monotonic()-time0}
OUT.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')
print(json.dumps(result,indent=2,sort_keys=True),flush=True)
