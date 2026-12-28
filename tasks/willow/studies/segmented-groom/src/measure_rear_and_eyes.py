"""Role-scoped actual source observation and fixed-camera geometric visibility.
Source F599 rear chroma segmentation preserves nontrivial holes. Same true
physical head-scale registration for all models; source yaw/crop is nominal.
Near-eye visibility is independently computed from actual head/hair P/I with
opaque geometric z-test, no model-generated eye truth or view-specific mesh.
"""
import json,sys,hashlib,os
from pathlib import Path
import numpy as np,cv2
from scipy import ndimage
from PIL import Image
D=Path(__file__).resolve().parent.parent/'dist';O=D.parent/'observations';IDS=sys.argv[1:] or ['G14','G15','G16','G17','G18'];W,H=295,374
p=O/'body-f599-crop.png';a=np.asarray(Image.open(p).convert('RGB')).astype(float);r,g,b=a.transpose(2,0,1);m=(r-b>14)&(r-g>3)&(r>135)&(g>110);m=ndimage.binary_closing(m,iterations=2);l,n=ndimage.label(m);c=np.bincount(l.ravel());c[0]=0;m=l==c.argmax();filled=ndimage.binary_fill_holes(m);holes=filled&~m;l,n=ndimage.label(holes);c=np.bincount(l.ravel());small=np.where((c>0)&(c<=16))[0];small=small[small!=0];m|=np.isin(l,small)
ss=.002*H/.92;M=np.array([[ss,0,W/2-230*ss],[0,ss,H/2-(1.789-1.475)*H/.92-53*ss]],float);tar=cv2.warpAffine(m.astype(np.uint8),M,(W,H),flags=cv2.INTER_NEAREST).astype(bool);lower=np.indices(tar.shape)[0]>=194
head_path=Path(os.environ['WILLOW_HEAD_MESH']);head=json.loads(head_path.read_text())
def raster(meshes,yaw):
 angle=np.deg2rad(yaw);right=np.array([np.cos(angle),0,-np.sin(angle)]);near=np.array([np.sin(angle),0,np.cos(angle)]);ct=np.array([0,1.612,0]);sc=H/.46;z=np.full((H,W),-np.inf);ids=np.full((H,W),-1,int)
 for mid,m in enumerate(meshes):
  p=np.asarray(m['P'],float);f=np.asarray(m['F'],int).reshape(-1,3);v=p-ct;tr=np.c_[v@right*sc+W/2,H/2-v[:,1]*sc,v@near][f]
  mn=np.floor(tr[:,:,:2].min(1)).astype(int);mx=np.ceil(tr[:,:,:2].max(1)).astype(int);valid=np.where((mx[:,0]>=0)&(mx[:,1]>=0)&(mn[:,0]<W)&(mn[:,1]<H))[0]
  for k in valid:
   a,b,c=tr[k];x0=max(0,mn[k,0]);x1=min(W-1,mx[k,0]);y0=max(0,mn[k,1]);y1=min(H-1,mx[k,1]);den=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1]);
   if abs(den)<1e-9:continue
   X,Y=np.meshgrid(np.arange(x0,x1+1)+.5,np.arange(y0,y1+1)+.5);u=((b[1]-c[1])*(X-c[0])+(c[0]-b[0])*(Y-c[1]))/den;v=((c[1]-a[1])*(X-c[0])+(a[0]-c[0])*(Y-c[1]))/den;w=1-u-v;dd=u*a[2]+v*b[2]+w*c[2];q=z[y0:y1+1,x0:x1+1];ok=(u>=-1e-7)&(v>=-1e-7)&(w>=-1e-7)&(dd>q);q[ok]=dd[ok];ids[y0:y1+1,x0:x1+1][ok]=mid
 return ids
A=[45,90,-90,-45];base={yaw:raster(head,yaw)for yaw in A};rows=[]
for id in IDS:
 cap=D/f'actual-{id}-crossing.png';b=np.asarray(Image.open(cap).convert('RGB'))[2*H:3*H,3*W:4*W];mask=np.max(np.abs(b.astype(int)-np.array([210,210,208])),axis=2)>9;L=tar&~mask;E=mask&~tar;I=tar&mask
 out=b.copy();out[L]=[230,73,49];out[E]=[60,150,246];Image.fromarray(out).save(D/f'{id}-rear-source-mask-comparison.png');mesh=json.loads((D/f'groom-{id}.json').read_text())['meshes'];eye=[]
 for yaw in A:
  prefix='R' if yaw>0 else'L';ix=next(j for j,m in enumerate(head)if m['name']==f'{prefix} actual iris region');sx=next(j for j,m in enumerate(head)if m['name']==f'{prefix} actual sclera region');ids=raster(head+mesh,yaw)
  a={k: int((base[yaw]==v).sum())for k,v in [('iris',ix),('sclera',sx)]};g={k:int((ids==v).sum())for k,v in [('iris',ix),('sclera',sx)]};eye.append({'yaw':yaw,'near_eye':prefix,'visible_without_hair_pixels':a,'visible_with_hair_pixels':g,'remaining_iris_fraction':g['iris']/max(a['iris'],1),'remaining_sclera_fraction':g['sclera']/max(a['sclera'],1)})
 rec={'candidate':id,'actual_screenshot_sha256':hashlib.sha256(cap.read_bytes()).hexdigest(),'rear_nominal_source_silhouette':{'iou':float(I.sum()/(tar|mask).sum()),'missing_fraction':float(L.sum()/tar.sum()),'extra_fraction':float(E.sum()/tar.sum()),'lower_iou':float((I&lower).sum()/((tar|mask)&lower).sum()),'lower_missing_fraction':float((L&lower).sum()/(tar&lower).sum())},'actual_eye_visibility':eye};rows.append(rec);print(id,rec['rear_nominal_source_silhouette'],[(k['yaw'],k['visible_without_hair_pixels']['iris'],k['visible_with_hair_pixels']['iris'])for k in eye],flush=True)
res={'actual_source_frame_png_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'actual_head_geometry_sha256':hashlib.sha256(head_path.read_bytes()).hexdigest(),'rear_mask_recipe':'F599 actual source crop; image-raster warm chroma threshold, close2, retain largest component, fill enclosed holes only <=16px. Same nominal physical front crown→chin scale .002m/px for all, rear crop anchor(230,53), 1.789m. Not true camera or exact requested geometry. Lower band y>=194px on stock full frame. Red missing, blue extra.','eye_recipe':'Actual same physical head P/I independently rastered with all opaque triangles at exact stock close camera 295×374, height .46m, center(0,1.612,0); near-eye iris/sclera ID pixel counts head only and with actual hair, no back-face filter (geometric conservative). Not photorealistic gaze or camera truth.','rows':rows};(D/os.environ.get('WILLOW_MEASURE_RECEIPT','G14-G18-source-geometry-measurements.json')).write_text(json.dumps(res,indent=2)+'\n')
