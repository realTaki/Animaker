"""Actual native previous/independent/assisted head-angle geometry, visible semantic cap/lock
owners and matched full-body reference raster. No hidden art/shape fitting."""
import runpy
globals().update(runpy.run_path(str(__import__('pathlib').Path(__file__).parent/'prior-hair-charts.py')))
from render_views import Camera,raster,clay,visible_edges
from posed_glb import join
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import distance_transform_edt
import cv2
base=json.loads((D/'stage/actual-comparison-receipt.json').read_text());reg=base['globalSourceRegistration'];W,H=reg['size']
models={'dense':s,'motion':D/'stage/pilot-motion.glb','prior':D/'stage/pilot-prior-assisted.glb'}
baselineRecords=[]
if len(sys.argv)>2:
 pre=json.loads((D/'stage/prior-view-diagnosis.json').read_text());assert pre['modelSHA']=={k:sha(v)for k,v in models.items()}; baselineRecords=pre['records'];models={'repair':Path(sys.argv[2])}
def score(a,b):
 ea=a&~cv2.erode(a.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool);eb=b&~cv2.erode(b.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
 x=distance_transform_edt(~ea);y=distance_transform_edt(~eb);roi=np.zeros_like(a);roi[125:435,90:210]=True;q=a&roi;z=b&roi
 return {'iou':float((a&b).sum()/(a|b).sum()),'symmetricContourMAEpx':float((x[eb].mean()+y[ea].mean())/2),'fixedCoreROI_IoU':float((q&z).sum()/(q|z).sum())}
reports=list(baselineRecords);st=time.monotonic()
hroster=[(0,0,360),(45,-45,360),(89,-90,335),(138,180,360),(182,90,385),(209,45,360)]
for label,path in models.items():
 G=PosedGLB(path);pp=G.parts();p,f,own=join(pp);one=np.repeat([not x.two_sided for x in pp],[len(x.triangles)for x in pp])
 hh=np.array([x.name.startswith('Hair')for x in pp]);hairmask=hh[own];cap=np.zeros(len(f),bool)
 if label=='dense':
  where=np.flatnonzero(hairmask);assert len(where)==len(F);cap[where]=np.isin(l[F[:,0]],[0,1])
 elif label in {'prior','repair'}:cap=np.array([x.name.startswith('Hair.Prior.ScalpSupport')for x in pp])[own]
 # Head framing true shared view with exact actual source old chart and current native geometry.
 for frame,yaw,xc in hroster:
  cam=Camera([0,1.4,-.012],.62,yaw,0,(340,300));xyz=cam(p)
  hit,bary,dep=raster(xyz,f,cam.size,one_sided=one)
  ok=hit>=0;sel=np.zeros_like(ok);sc=np.zeros_like(ok);sel[ok]=hairmask[hit[ok]];sc[ok]=cap[hit[ok]]
  a=np.array(Image.open(D/f'views/frame{frame}.png').convert('RGB'));ratio=(.23/506)*340/.62;M=np.array([[ratio,0,150-ratio*xc],[0,ratio,170-(1.665-1.4)*340/.62-ratio*181]])
  pic=cv2.warpAffine(a,M,(300,340),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(185,190,199))
  # Descriptive visible hair pigment proxy on actual source crop, dark blue with fixed ROI (not exact semantic mask).
  rgb=pic.astype(float);src=(rgb[:,:,2]-rgb[:,:,0]>14)&(rgb[:,:,2]-rgb[:,:,1]>5)&(rgb[:,:,0]<110)
  roi=np.zeros_like(src);roi[12:182,45:255]=True;src &= roi;s2=sel&roi
  iou=float((src&s2).sum()/max((src|s2).sum(),1))
  if label in {'prior','repair'}:
   im=clay(p,f,hit,cam);wire=visible_edges(xyz,f,dep,.0009);im[wire]=[64,82,100]
   cv2.drawContours(im,cv2.findContours(src.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0],-1,(204,78,67),1)
   Image.fromarray(im).save(D/f'views/{label}-bust-wire-overlay-f{frame}.png')
  reports.append({'model':label,'sourceFrame':frame,'yaw':yaw,'visibleHairPx':int(sel.sum()),'visibleSupportCapPx':int(sc.sum()),'visibleCapShare':float(sc.sum()/max(sel.sum(),1)),'fixedUpperROIVisibleDarkBlueProxyIoU':iou})
 for row in base['sourceFrames']:
  sf,yaw=row['frame'],row['yawApprox'];a=np.array(Image.open(D/f'views/source-mask-f{sf}.png'))>0
  cam=Camera(reg['cameraTarget'],reg['span'],yaw,0,(H,W));hit,_,dep=raster(cam(p),f,cam.size,one_sided=one);out=hit>=0
  if label in {'prior','repair'}:
   Image.fromarray(out.astype(np.uint8)*255).save(D/f'views/{label}-mask-f{sf}.png')
  reports.append({'model':label,'fullFrame':sf,'yaw':yaw,**score(a,out)})
 print(label,[(r['sourceFrame'],r['visibleSupportCapPx'],r['visibleHairPx'])for r in reports if r['model']==label and 'sourceFrame'in r],flush=True)
res={'modelSHA':{**(pre['modelSHA'] if baselineRecords else {}),**{k:sha(v)for k,v in models.items()}},'sourceRegistrationSHA':sha(D/'stage/actual-comparison-receipt.json'),'records':reports,'seconds':time.monotonic()-st,'scope':'physical opaque native depth, same exact six model cameras, actual AI source yaw/projection approximate; fixed upper ROI dark-blue RGB proxy not semantic truth; full contours same historical source masks.'}
out=D/'stage'/('prior-repair-view-diagnosis.json'if 'repair'in models else'prior-view-diagnosis.json');out.write_text(json.dumps(res,indent=2));print('DONE',res['seconds'],sha(out),flush=True)
