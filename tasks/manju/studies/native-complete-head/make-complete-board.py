"""Actual source/ordinary color/clay/true contour/actual visible triangle wire.
No synthesized comparison. Registration fixed and source below collar unknown."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import numpy as np
from scipy import ndimage as ndi
import json,hashlib,os
D=Path(__file__).resolve().parent;O=Path(os.environ.get('ANIMA_COMPLETE_DIR',str(D)));ST=D.parent.parent
frames=[0,45,86,115,138,176];cams=json.loads((ST/'registered-cameras.json').read_text())['frames'];cams.update(json.loads((D/'extra-cameras.json').read_text())['frames'])
W,H=310,360;im=Image.open(O/'native-complete-actual.png').convert('RGB')
font=ImageFont.load_default();c=Image.new('RGB',(len(frames)*W,5*(H+24)),'#f7f6f2');draw=ImageDraw.Draw(c)
names=['ACTUAL SOURCE / approximate fixed matching cameras','COMPLETE native head / standard GLTFLoader color','SAME actual physical head / common clay','TRUE registered silhouette overlay: source red / model cyan; lower collar unscored','ACTUAL visible indexed triangle wire (not conceptual grid)']
for r,l in enumerate(names):draw.text((8,r*(H+24)+2),l,font=font,fill='#172434')
contours={}
for j,f in enumerate(frames):
 p=D/f'source-f{f:03d}.png' if f in(45,115) else ST/'source'/f'crop-f{f:03d}.png';mp=D/f'whole-f{f:03d}.png' if f in(45,115)else ST/'source'/f'whole-f{f:03d}.png'
 s=Image.open(p).convert('RGB');ref=np.asarray(Image.open(mp))>128;actual=np.asarray(im.crop((j*W,3*H,(j+1)*W,4*H))).max(2)>128
 # Same matched source image; source garment/neck lower boundary unknown.
 # Ignore below fixed y308; some source collars begin there.
 valid=np.indices(ref.shape)[0]<=308;rr=ref&valid;aa=actual&valid
 re=rr&~ndi.binary_erosion(rr);ae=aa&~ndi.binary_erosion(aa);re[308:]=False;ae[308:]=False
 rgb=np.array(s);rgb[re]=[230,37,65];rgb[ae]=[20,184,222];rgb[re&ae]=[125,66,195];overlay=Image.fromarray(rgb)
 cells=[s,im.crop((j*W,0,(j+1)*W,H)),im.crop((j*W,H,(j+1)*W,2*H)),overlay,im.crop((j*W,2*H,(j+1)*W,3*H))]
 for r,img in enumerate(cells):
  y=r*(H+24);draw.text((j*W+8,y+13),f'f{f:03d} {cams[str(f)]["yaw"]:+.1f} deg',font=font,fill='#45536a');c.paste(img,(j*W,y+24))
 # Actual semantic source silhouette vs true ordinary model mask. Separate
 # observed exact rendered mask from pixel contour only; no 3D truth.
 def edge_stats(x,y):
  a=x&~ndi.binary_erosion(x);b=y&~ndi.binary_erosion(y);a[308:]=False;b[308:]=False
  d1=ndi.distance_transform_edt(~b)[a];d2=ndi.distance_transform_edt(~a)[b];z=np.r_[d1,d2]
  return [float(z.mean()),float(np.percentile(z,95))]
 contours[str(f)]={'sourceVsActualMaskIoU':float(np.count_nonzero(rr&aa)/np.count_nonzero(rr|aa)),'symmetricBoundaryMeanP95Px':edge_stats(rr,aa),'observedMaskPixels':int(rr.sum()),'actualMaskPixels':int(aa.sum())}
c.thumbnail((1450,1500));c.save(O/'complete-source-board.jpg',quality=93)
stock=Image.new('RGB',(6*W,H+28),'#f7f6f2');z=ImageDraw.Draw(stock)
for j,a in enumerate([0,45,90,135,180,270]):
 z.text((j*W+8,8),f'Actual fixed rotation {a} deg',font=font,fill='#24344a');stock.paste(im.crop((j*W,4*H,(j+1)*W,5*H)),(j*W,28))
stock.thumbnail((1450,400));stock.save(O/'complete-stock-angles.jpg',quality=93)
(O/'complete-contour-receipt.json').write_text(json.dumps({'scope':'Actual semantic silhouette rendered by ordinary GLTFLoader, actual source whole mask visible y<=308; known historical approximate pose, no reference depth, no lower collar claim. Source matching camera from prior registered + two extra prior Q7 f45/f115.', 'actualReceiptSha256':hashlib.sha256((O/'native-complete-actual.png.json').read_bytes()).hexdigest(),'metrics':contours},indent=2)+'\n')
print(json.dumps(contours,indent=2))
