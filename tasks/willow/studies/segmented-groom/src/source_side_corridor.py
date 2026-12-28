"""Actual Willow body-video side hair region observations; not calibrated truth.
A manual polygon isolates visible long side hair from similar skin/cloth RGB.
Pixel mask preserves genuine nontrivial holes. Same nominal head scale/actual
fixed nose anchor used for all comparisons. No synthetic hair target.
"""
from pathlib import Path
import json,sys,hashlib
from PIL import Image,ImageDraw
import cv2,numpy as np
from scipy import ndimage
D=Path(__file__).resolve().parent.parent/'dist';O=D.parent/'observations';W,H=295,374;SC=H/.92;SS=.002*SC;NOSE_3D=[0,1.56690598,.1333563];Y=1.475
obs={559:{'yaw':90,'nose':[155,166],'polygon':[[209,175],[300,150],[307,185],[319,216],[333,242],[346,272],[355,297],[358,324],[351,351],[339,377],[329,398],[314,419],[302,435],[296,432],[285,420],[282,400],[274,374],[266,366],[258,346],[261,324],[269,307],[270,287],[264,268],[253,248],[239,232],[224,219],[215,206],[212,190]]},659:{'yaw':-90,'nose':[286,158],'polygon':[[140,150],[137,175],[127,202],[112,231],[99,260],[92,290],[93,320],[99,348],[104,377],[116,403],[120,390],[134,372],[143,380],[156,376],[166,367],[171,344],[172,315],[177,283],[181,258],[190,230],[205,210],[213,187],[222,166]]}}
ids=sys.argv[1:]or ['G18'];rows=[]
for f,r in obs.items():
 path=O/f'body-f{f:03}-crop.png';src=np.asarray(Image.open(path).convert('RGB'));a=src.astype(float);red,green,blue=a.transpose(2,0,1);poly=np.zeros(a.shape[:2],np.uint8);cv2.fillPoly(poly,[np.array(r['polygon'],np.int32)],1);warm=(red-blue>14)&(red-green>3)&(red>135)&(green>110);m=ndimage.binary_closing(warm&(poly>0),iterations=2)&(poly>0);holes=ndimage.binary_fill_holes(m)&~m;l,n=ndimage.label(holes);cs=np.bincount(l.ravel());small=np.where((cs>0)&(cs<=16))[0];m|=np.isin(l,small[small!=0]);ang=np.deg2rad(r['yaw']);right=np.array([np.cos(ang),0,-np.sin(ang)]);p=np.asarray(NOSE_3D);proj=np.array([W/2+p@right*SC,H/2-(p[1]-Y)*SC]);shift=proj-np.asarray(r['nose'])*SS;aff=np.array([[SS,0,shift[0]],[0,SS,shift[1]]]);target=cv2.warpAffine(m.astype(np.uint8),aff,(W,H),flags=cv2.INTER_NEAREST).astype(bool)
 # Restrict actual comparison to visible lower side target support. Source
 # segmented upper face/hair deliberately not used for this corridor question.
 support_y=(np.indices(target.shape)[0]>=round(SS*175+shift[1]));target &= support_y
 for id in ids:
  raw=np.asarray(Image.open(D/f'actual-{id}-crossing.png').convert('RGB'));j={90:2,-90:4}[r['yaw']];b=raw[2*H:3*H,j*W:(j+1)*W];mask=(np.max(np.abs(b.astype(int)-[210,210,208]),axis=2)>9)&support_y;L=target&~mask;E=mask&~target;I=target&mask;out=b.copy();out[L]=[230,73,49];out[E]=[60,150,246];im=Image.fromarray(out);im.save(D/f'{id}-side-{f}-coverage.png');np.savez_compressed(D/f'{id}-side-{f}-local.npz',source=target,current=mask,missing=L,extra=E,affine=aff);rec={'id':id,'source_frame':f,'yaw_nominal':r['yaw'],'source_crop_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'source_mask_pixels':int(target.sum()),'target_support_overlap':float(I.sum()/target.sum()),'missing':float(L.sum()/target.sum()),'union_iou':float(I.sum()/(target|mask).sum()),'extra':float(E.sum()/target.sum())};rows.append(rec);print(rec)
  # Actual missing region row support summary, only for independent authoring.
  for py in range(190,431,20):
   yy=round(SS*py+shift[1]);sel=L[max(0,yy-2):yy+3].any(0);xs=np.where(sel)[0];inds=np.split(xs,np.where(np.diff(xs)>1)[0]+1)if len(xs)else []
   print(py,[[round((q[0]-shift[0])/SS),round((q[-1]-shift[0])/SS)]for q in inds if len(q)>2])
(D/'actual-side-corridor-receipt.json').write_text(json.dumps({'observations':obs,'source_scale_m_px':.002,'fixed_nominal_nose_registration':NOSE_3D,'camera_target_y_m':Y,'camera_height_m':.92,'rows':rows,'caveat':'Manual true source hair polygon + warm chroma, preserves larger gray holes. Not calibrated 3D truth, source video sides differ. Both source and prediction restricted to identical y>=175 source-plane support (corrected prior mismatch where only prediction was cropped). Target support overlap (recall) measures only the manually isolated long side region; off-target includes any other model hair outside this semantic region.'},indent=2)+'\n')
