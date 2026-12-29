"""Read-only same-camera diagnostic after the frozen V3+motion and art revision.
Original six source masks and calibration exact from actual-comparison-receipt, no new registration."""
from pathlib import Path
import sys,json,hashlib,time
import numpy as np,cv2
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import distance_transform_edt
R=Path(sys.argv[1]);D=Path(__file__).parent;sys.path.insert(0,str(R/'base/qa'))
from posed_glb import PosedGLB,join
from render_views import Camera,raster,clay,visible_edges
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
base=json.loads((D/'stage/actual-comparison-receipt.json').read_text())
reg=base['globalSourceRegistration'];W,H=reg['size'];span=reg['span'];target=reg['cameraTarget']
def boundary(mask):return mask & ~cv2.erode(mask.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
def score(a,b):
 ea,eb=boundary(a),boundary(b);x=distance_transform_edt(~ea);y=distance_transform_edt(~eb)
 roi=np.zeros_like(a);roi[125:435,90:210]=True;q=a&roi;z=b&roi
 return {'iou':float((a&b).sum()/(a|b).sum()),'symmetricContourMAEpx':float((x[eb].mean()+y[ea].mean())/2),'fixedCoreROI_IoU':float((q&z).sum()/(q|z).sum()),'sourceAreaPx':int(a.sum()),'nativeAreaPx':int(b.sum())}
models={'motion':D/'stage/pilot-motion.glb','art':D/'stage/pilot-art.glb'}
results=[];start=time.monotonic()
for label,path in models.items():
 g=PosedGLB(path);parts=g.parts();P,F,owner=join(parts);one=np.repeat([not p.two_sided for p in parts],[len(p.triangles)for p in parts])
 for s in base['sourceFrames']:
  f,yaw=s['frame'],s['yawApprox'];p=D/f'views/source-mask-f{f}.png';assert sha(p)==s['registeredMaskSHA']
  a=np.array(Image.open(p))>0;cam=Camera(target,span,yaw,0,(H,W));xyz=cam(P);hit,bary,dep=raster(xyz,F,cam.size,one_sided=one);mask=hit>=0
  pp=D/f'views/{label}-mask-f{f}.png';Image.fromarray(mask.astype(np.uint8)*255).save(pp)
  r={'model':label,'frame':f,'yawNominal':yaw,**score(a,mask),'maskSHA':sha(pp)};results.append(r)
  if label=='motion':
   previous=np.array(Image.open(D/f'views/final-mask-f{f}.png'))>0;r['oldV3MaskDifferencePx']=int((mask!=previous).sum())
  else:
   im=clay(P,F,hit,cam);wire=visible_edges(xyz,F,dep,.0009);im[wire]=[64,82,100]
   cv2.drawContours(im,cv2.findContours(a.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0],-1,(204,78,67),1)
   Image.fromarray(im).save(D/f'views/art-wire-overlay-f{f}.png')
 print(label,[(r['frame'],round(r['iou'],4),round(r['symmetricContourMAEpx'],3))for r in results if r['model']==label],flush=True)
receipt={'modelSHA':{k:sha(p)for k,p in models.items()},'priorRegistrationReceiptSHA':sha(D/'stage/actual-comparison-receipt.json'),'metrics':results,'timingSeconds':time.monotonic()-start,'scope':'historical same six approximate-yaw source views, no exact held registration; source masks and camera exact frozen prior'}
(D/'stage/art-comparison-receipt.json').write_text(json.dumps(receipt,indent=2))
print('receipt',sha(D/'stage/art-comparison-receipt.json'),receipt['timingSeconds'])
