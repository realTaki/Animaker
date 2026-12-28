"""Read-only official CPU v1 audit: direct pinned TFLite only, no GMR/fitter.
Reproduce both existing local ROI modes and exact pinned official ROI affine.
Use actual full CPU receipt projected sparse positions and original human
control. Neutral actual-model PnP is a separate projection sanity probe.
"""
import argparse,ast,hashlib,json,time
from pathlib import Path
import numpy as np,cv2
from PIL import Image,ImageDraw,ImageFont
from ai_edge_litert.interpreter import Interpreter
from gnm.shape import gnm_numpy,gnm_landmarks
ap=argparse.ArgumentParser();ap.add_argument('--original',type=Path,required=True);ap.add_argument('--receipt',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();R=a.original;Q=a.receipt;D=a.out
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dsha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
cfg=json.loads((R/'config.json').read_text());prior=json.loads((R/'out/result.json').read_text());full=json.loads((Q/'receipt.json').read_text())
assert full['sourceCommit']==cfg['upstream_commit']=='69a73d4e70c0daacdb2af9e71cc8e52260868781'
assert sha(R/'config.json')=='fa4452242ce4c8262cb9b58c0bb202db9dec52886794810902bef788c7b109d5'
weights=R/'weights';assert sha(weights/'gnm_head.npz')==cfg['model_sha256']and sha(weights/'glr_head_small.tflite')==cfg['glr_sha256']
src=R/'kaggle/cpu/trial.py';tree=ast.parse(src.read_text());inputs=ast.literal_eval(next(x.value for x in tree.body if isinstance(x,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='INPUTS'for t in x.targets)))
model=gnm_numpy.GNM.from_custom_file(weights/'gnm_head.npz');lmtype=gnm_landmarks.GNMLandmarksType.HEAD_SPARSE_68;V,S=model.vertices_and_landmarks(lmtype);H=float(np.ptp(V[:,1]));names=list(cfg['points']);f=np.array([S[inds].mean(0)for inds in cfg['points'].values()])
meta=json.loads((weights/'glr_metadata.json').read_text());md=meta['signatures'][0]['tasks'][0]['landmarks'];ids=np.array(md['landmark_indices'],int)
assert len(ids)==729 and meta['roi_info']=={'roi_size':{'width':448,'height':448},'expansion_factor':.2,'use_full_image':False,'crop_to_image':False,'padding_mode':'constant'}
dist=np.linalg.norm(f[:,None]-V[ids][None,:],axis=2)/H;near=dist.argmin(1);assert np.array_equal(near,dist[:,:663].argmin(1));nearDist=dist[np.arange(len(names)),near]
# independently map individual constituent sparse points, then average
# mapped predictions for multi-point upper/lower labels, separate from the
# original nearest-to-average approximation.
pnear=np.linalg.norm(S[:,None]-V[ids][None,:],axis=2).argmin(1)
assert np.all(np.diff(f[[0,1,4,5],0])>0) and f[2,1]>f[3,1] and f[6,1]>f[7,1] and f[8,1]>f[9,1]>f[11,1]
assert f[9,0]<f[10,0]
topo=gnm_landmarks.load_landmarks(lmtype)
assert np.max(abs(np.sum(V[topo.indices]*topo.weights[...,None],axis=-2)-S))<1e-6
# CPU predictor private local weights exact original pinned TFLite, same
# uint8 RGB signature on direct image or official ROI. No training/fitting.
it=Interpreter(model_path=str(weights/'glr_head_small.tflite'),num_threads=2);it.allocate_tensors();sig=it.get_signature_runner('serving_default')
def official_roi(im,pts):
 # Pinned trial.py box. Pinned Rectangle/ROI: float32 center, square
 # fit_aspect_ratio, expand 1+0.2, constant-zero OpenCV border,
 # INTER_LINEAR warp, prescale only when ROI scale*2 <1.
 a=pts.min(0);b=pts.max(0);w,h=b-a
 box=np.array([a[0]-.13*w,a[1]-.45*h,b[0]+.13*w,b[1]+.05*h],np.float32)
 x=box[:2];size=box[2:]-x;center=x+size/2
 ss=np.float32(max(float(size[0]),float(size[1])));sq=np.array([ss,ss],np.float32)
 top=(center-sq/2).astype(np.float32);center=top+sq/2
 sq=(sq*1.2).astype(np.float32);top=(center-sq/2).astype(np.float32)
 d=np.array([448.,448.],np.float32);scale=d/sq;M=np.hstack([np.diag(scale),(-top*scale)[:,None]]).astype(np.float32)
 inv=np.hstack([np.diag(sq/d),top[:,None]]).astype(np.float32)
 sc=float(np.mean(d/sq))*2
 ar=np.asarray(im,dtype=np.uint8)
 if sc<1:
  ar=cv2.resize(ar,None,fx=sc,fy=sc,interpolation=cv2.INTER_AREA);M=M@np.diag([1/sc,1/sc,1.])
 crop=cv2.warpAffine(ar,M,(448,448),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
 return crop,inv,box,sq,top
def raw(im):
 p=sig(image=np.asarray(im,dtype=np.uint8)[None]);x=np.asarray(p[md['coordinates_key']][0],np.float32);s=np.sqrt(np.maximum(p[md['variances_key']][0,:,0],0))
 assert x.shape==(729,2)and np.isfinite(x).all()and np.isfinite(s).all()
 return x,s
def read_local_cases():
 for z in inputs:
  r=next(r for r in cfg['roster']if r['role']==z['role']and r['frame']==z['frame'])
  assert r['points']==z['points']and r['crop']==z['crop']and z['sparseMap']==cfg['points']
  local=Image.open(R/'inputs'/r['input']).convert('RGB');kg=Image.open(Q/(r['role']+'-input.png')).convert('RGB')
  assert local.size==kg.size==(448,448)and np.array_equal(np.asarray(local),np.asarray(kg))
  assert dsha(np.asarray(kg))==z['cloudCropRGBSHA256']==next(c for c in full['cases']if c['role']==r['role'])['cropRGBSHA256']
  yield r,kg
 r=next(r for r in cfg['roster']if r['role']=='human');yield r,Image.open(R/'inputs'/r['input']).convert('RGB')
def mae(a,b):return float(np.linalg.norm(np.asarray(a)-np.asarray(b),axis=-1).mean())
def pack(x,sg,pts):
 g=x[near];multi=np.array([x[pnear[inds]].mean(0)for inds in cfg['points'].values()])
 return {'manualMappedNearestMeanPx':mae(g,pts),'manualMappedConstituentAverageMeanPx':mae(multi,pts),'within5Nearest':int((np.linalg.norm(g-pts,axis=1)<=5).sum()),'nearestMeanSigmaPx':float(sg[near].mean()),'fullPredictedXRange':np.min(x,0).tolist()+np.max(x,0).tolist(),'nearestProjected':g.tolist(),'constituentAverageProjected':multi.tolist()}
def apply(m,x):return np.asarray(np.einsum('ij,nj->ni',m[:,:2],x)+m[:,2],np.float32)
# Actual fixed camera/PnP convention control. Use actual neutral GNM dense
# vertex correspondences and already predicted GLR labels inside image,
# independent of fitted GMR identity/expression. Not the full trial repeat.
def pnp_control(x,sg):
 valid=(x[:,0]>=0)&(x[:,0]<448)&(x[:,1]>=0)&(x[:,1]<448)&np.isfinite(sg)
 K=np.array([[448.,0,224.],[0,448.,224.],[0,0,1.]])
 points=np.asarray(V[ids],float);cv2.setRNGSeed(1729)
 success,rv,tv,inl=cv2.solvePnPRansac(points[valid],np.asarray(x[valid],float),K,np.zeros((4,1)),iterationsCount=100,reprojectionError=8.,confidence=.99,flags=cv2.SOLVEPNP_EPNP)
 if not success:return {'success':False,'valid729Count':int(valid.sum())}
 rot,_=cv2.Rodrigues(rv);cam=points@rot.T+tv.reshape(1,3);xy=cam[:,:2]/cam[:,2,None]*[448.,448.]+[224.,224.]
 cv,_=cv2.projectPoints(points,rv,tv,K,np.zeros((4,1)));cv=cv.reshape(-1,2)
 assert np.max(abs(xy-cv))<1e-6
 return {'success':True,'valid729Count':int(valid.sum()),'inlierCount':int(len(inl)),'neutralGLRMeanReprojectionPx':mae(xy[valid],x[valid]),'neutralGLRInlierMeanPx':mae(xy[valid][inl[:,0]],x[valid][inl[:,0]]),'positiveDepthFraction':float((cam[:,2]>0).mean()),'numpyVsOpenCVProjectionMaxPx':float(abs(xy-cv).max())}
res=[];panels=[]
for r,im in read_local_cases():
 role=r['role'];pts=np.array([r['points'][k]for k in names],float)
 rr={'role':role,'frame':r['frame'],'sourceRgbSha256':dsha(np.asarray(im)),'localSourceCropPngSha256':sha(R/'inputs'/r['input']),'semanticMappingNearestWithinHeadH':float(nearDist.max()),'modes':{}}
 if role!='human':rr['exactKaggleSourceRgb']=True
 # Exact previous head/faceRegistered controls.
 a0=pts.min(0);a1=pts.max(0);c=(a0+a1)/2;sz=float(np.max(a1-a0)*1.6);c[1]-=.10*sz;x0,y0=c-sz/2;scale=sz/448
 localFace=im.transform((448,448),Image.Transform.AFFINE,(scale,0,x0,0,scale,y0),resample=Image.Resampling.BILINEAR)
 x,s=raw(im);head=x;rr['modes']['head']=pack(x,s,pts);rr['modes']['head']['cropRgbSha256']=dsha(np.asarray(im))
 x,s=raw(localFace);lf=x*scale+[x0,y0];rr['modes']['faceRegistered']=pack(lf,s*scale,pts);rr['modes']['faceRegistered']['cropRgbSha256']=dsha(np.asarray(localFace))
 for m in ('head','faceRegistered'):
  old=next(x for x in prior['glrRows']if x['role']==role and x['frame']==r['frame']and x['crop']==m)
  d=rr['modes'][m]['manualMappedNearestMeanPx']-old['manualPointMaePx'];assert abs(d)<2e-5,(role,m,d);rr['modes'][m]['priorRecordedMaeDifference']=float(d)
 crop,inv,box,size,top=official_roi(im,pts);x,s=raw(crop);official=apply(inv,x);ss=s*float(size.mean()/448)
 rr['officialRegisteredBoxXYXY']=box.tolist();rr['officialROIOriginXY']=top.tolist();rr['officialROISize']=size.tolist()
 M=cv2.invertAffineTransform(inv)
 rr['actualAffineRoundtripMaxPx']=float(abs(apply(inv,apply(M,pts.astype(np.float32)))-pts).max())
 rr['modes']['officialROI']=pack(official,ss,pts);rr['modes']['officialROI']['cropRgbSha256']=dsha(crop);rr['modes']['officialROI']['rawROIPixelRange']=np.r_[x.min(0),x.max(0)].tolist()
 rr['coordinateAblationDiagnostic']={'correctXYInverse':mae(official[near],pts),'noROIInverse':mae(x[near],pts),'swapXYThenInverse':mae(apply(inv,x[:,::-1])[near],pts),'horizontalFlipThenInverse':mae(apply(inv,np.c_[448-x[:,0],x[:,1]])[near],pts),'verticalFlipThenInverse':mae(apply(inv,np.c_[x[:,0],448-x[:,1]])[near],pts)}
 rr['neutralActualModelPnP']=pnp_control(official,ss)
 cf=None
 if role!='human':
  cf=next(x for x in full['cases']if x['role']==role);a=np.asarray(cf['initialGmrPnp']['sparseProjected']);b=np.asarray(cf['final']['sparseProjected'])
  err1=mae(a,pts);err2=mae(b,pts);assert abs(err1-cf['initialGmrPnp']['manualSparseMeanPx'])<1e-8 and abs(err2-cf['final']['manualSparseMeanPx'])<1e-8
  rr['fullKaggleCPUv1']={'manualInitialMeanPx':err1,'manualFinalMeanPx':err2,'denseInitialGLRMAE':cf['initialGmrPnp']['glrMeanPx'],'denseFinalGLRMAE':cf['final']['glrMeanPx'],'directOfficialROIGLRNearToFinalSparseMeanPx':mae(official[near],b),'directOfficialROIGLRConstituentAverageToFinalSparseMeanPx':mae(np.array(rr['modes']['officialROI']['constituentAverageProjected']),b),'directFullHeadGLRToFinalSparseMeanPx':mae(head[near],b),'denseDirectTargetApproxNearestToInitialSparseMeanPx':mae(official[near],a),'manualMeanRecordedExact':True}
  final=b
 else:final=None
 res.append(rr);panels.append((role,im,crop,pts,head[near],lf[near],official[near],final));print(role,'head',rr['modes']['head']['manualMappedNearestMeanPx'],'faceRegistered',rr['modes']['faceRegistered']['manualMappedNearestMeanPx'],'officialROI',rr['modes']['officialROI']['manualMappedNearestMeanPx'],'full',rr.get('fullKaggleCPUv1'), 'PnP',rr['neutralActualModelPnP'],flush=True)
# Ordinary actual direct source overlays, no generated fake 3D. Human
# control is the same original human sample, not new GMR/shape fit.
w=230;h=265;board=Image.new('RGB',(6*w,52+4*h),'white');draw=ImageDraw.Draw(board);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',13);bold=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',14)
cols=['Actual manual reference','Direct GLR full head','Direct GLR old face ROI','Recreated official ROI','GLR official ROI mapped','Full CPU v1 fit sparse']
for i,s in enumerate(cols):draw.text((i*w+5,8),s,font=bold,fill='black')
draw.text((5,29),'Cyan = manual marks; red = direct predicted mapped points / residual; orange = final full fitter sparse residual; person = prior human control only',font=font,fill='black')
def overlay(im,p,q=None,colour='#e10045'):
 z=im.copy();d=ImageDraw.Draw(z)
 for i,(x,y) in enumerate(p):
  d.ellipse((x-2.7,y-2.7,x+2.7,y+2.7),fill='#00dce7')
  if q is not None:
   a,b=q[i];d.line((x,y,a,b),fill=colour,width=1);d.ellipse((a-2.2,b-2.2,a+2.2,b+2.2),fill=colour)
 return z
for i,(role,im,cr,pts,head,face,off,final)in enumerate(panels):
 ims=[overlay(im,pts),overlay(im,pts,head),overlay(im,pts,face),Image.fromarray(cr),overlay(im,pts,off),overlay(im,pts,final,'#ff7b00')if final is not None else Image.new('RGB',(448,448),(230,230,230))]
 if final is None:ImageDraw.Draw(ims[-1]).text((100,210),'Not a full-fit case',fill='black',font=bold)
 for j,z in enumerate(ims):board.paste(z.resize((w,w)),(j*w,52+i*h))
 r=res[i];t=f"{role}: direct manual MAE head {r['modes']['head']['manualMappedNearestMeanPx']:.2f}, old face {r['modes']['faceRegistered']['manualMappedNearestMeanPx']:.2f}, official ROI {r['modes']['officialROI']['manualMappedNearestMeanPx']:.2f} px"
 if final is not None:t+=f"; full final {r['fullKaggleCPUv1']['manualFinalMeanPx']:.2f}px"
 draw.text((5,52+i*h+w+6),t,font=bold,fill='black')
board.save(D/'actual-glr-coordinate-audit.jpg',quality=91)
out={'scope':'Same actual pinned source/crops and source official commit ROI preprocessing independently recreated via OpenCV; exact local TFLite GLR direct prediction (no GMR/JAX fit). Nearest sparse approximation is not dense truth; alternate axis checks are diagnostics only. Original full CPU v1 did not save full camera/vertices/actual dense targets, so no exact numerical full PnP/forward independent replay; neutral actual-model control verifies unit/projection conventions only.','actualModelSha256':cfg['model_sha256'],'GLRSha256':cfg['glr_sha256'],'GLRMetadataSha256':sha(weights/'glr_metadata.json'),'originalFullCPUReceiptSha256':sha(Q/'receipt.json'),'originalFullCPUCodeSha256':sha(src),'originalConfigSha256':sha(R/'config.json'),'officialSourceCommit':full['sourceCommit'],'officialSourceAuditFiles':[x for x in full['sourceFiles']if any(k in x[0]for k in ('roi_inference_model.py','region_of_interest.py','core/rectangle.py','predictors/landmarks.py','processors/landmarks.py','pnp_initializer.py','initialization/pnp.py','fitter/camera.py','forward.py','processors/intrinsics.py','sample_data_loader.py'))],'runtime':{'cv2':cv2.__version__,'numpy':np.__version__,'threads':2},'mapping':[{ 'label':n,'sourceSparseIndices':cfg['points'][n],'nearestGLRIndex':int(j),'nearestDistanceHeadH':float(d),'constituentGLRIndices':pnear[cfg['points'][n]].tolist()}for n,j,d in zip(names,near,nearDist)],'cases':res,'actualBoardSha256':sha(D/'actual-glr-coordinate-audit.jpg')}
(D/'receipt.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print('result',sha(D/'receipt.json'),'board',out['actualBoardSha256'])
