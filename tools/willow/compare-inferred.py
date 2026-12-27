"""Private image evaluation; no reference pixels in Git.  Usage:
python tools/willow/compare-inferred.py REFERENCE_PNG RENDER_DIRECTORY
The inferred bare-head sheet is not observed footage. 0 and 90 supplied seed
measurements; 30 and 60 are held out. Only a single global image translation
per orientation and a shared metres/mm scale are fitted, not feature warps.
"""
from pathlib import Path
import sys,json
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import binary_closing,binary_fill_holes,label,binary_erosion,distance_transform_edt
ref=Image.open(sys.argv[1]).convert('RGB');out=Path(sys.argv[2])
if ref.size!=(1774,887):raise SystemExit(f'Unexpected inferred reference dimensions: {ref.size}')
angles=[0,-30,-60,-90,180]
centres=[300,624,936,1260,1588]
scale=(.44/Image.open(out/'bare-0.png').width)/.00104
metrics=[]
W,H=300,276
canvas=Image.new('RGB',(5*W,3*H+75),'#f7f2ea');draw=ImageDraw.Draw(canvas)
try:f=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',17)
except:f=ImageFont.load_default()
assetLabel=sys.argv[3] if len(sys.argv)>3 else 'ACTUAL FIXED 3D'
draw.text((16,12),'INFERRED BARE-HEAD REFERENCE  /  '+assetLabel+'  /  CONTOUR OVERLAP',fill='#43352d',font=f)
draw.text((16,37),'Generated inferred views (not observed film). Shared physical scale; translation at crown only.',fill='#5a5148',font=f)
def largest(a):
 labels,n=label(a);count=np.bincount(labels.ravel());count[0]=0
 return binary_fill_holes(labels==np.argmax(count)) if n else a
for i,(yaw,cx) in enumerate(zip(angles,centres)):
 crop=ref.crop((cx-W//2,485,cx+W//2,485+H));a=np.asarray(crop).astype(float)
 # Warm facial pigment separates the head from its off-white background.
 mask=largest(binary_closing((a[:,:,0]-a[:,:,1]>8)&(a[:,:,0]-a[:,:,2]>13)&(a[:,:,0]>100)&(a[:,:,1]>90),iterations=2))
 # Remove collar/neck-only region from the actual head comparison.
 mask[252:,:]=False
 cap=Image.open(out/f'bare-{yaw}.png').convert('RGBA')
 rm=np.asarray(cap.getchannel('A'))>96
 C=np.argwhere(rm);R=np.argwhere(mask);assert len(C)>100 and len(R)>100
 yt=C[:,0].min();rt=R[:,0].min()
 x_top=np.median(C[C[:,0]<yt+12,1]);r_top=np.median(R[R[:,0]<rt+8,1])
 sz=tuple(round(n*scale) for n in cap.size);cap=cap.resize(sz,Image.Resampling.LANCZOS)
 dx=round(r_top-x_top*scale);dy=round(rt-yt*scale)
 actual=Image.new('RGBA',(W,H),(0,0,0,0));actual.paste(cap,(dx,dy),cap)
 am=np.asarray(actual.getchannel('A'))>75;am[252:,:]=False
 inter=np.count_nonzero(mask&am);union=np.count_nonzero(mask|am)
 b1=mask ^ binary_erosion(mask);b2=am ^ binary_erosion(am)
 if b1.any() and b2.any():
  d1=distance_transform_edt(~b1);d2=distance_transform_edt(~b2)
  boundary=(d1[b2].mean()+d2[b1].mean())/2*.00104*1000
 else:boundary=None
 metrics.append(dict(referenceYaw=abs(yaw),renderYaw=yaw,holdout=abs(yaw) in [30,60],IoU=round(inter/union,4),symmetricContourMm=round(float(boundary),2) if boundary is not None else None,translationPx=[dx,dy]))
 x=i*W;y=65
 canvas.paste(crop,(x,y));canvas.paste(actual,(x,y+H),actual)
 # Distinct contour lines, with overlap drawn dark green.
 over=np.full((H,W,3),[247,242,234],dtype=np.uint8)
 over[mask|am]=[237,229,218];over[binary_closing(b1,iterations=1)]=[211,72,68]
 over[binary_closing(b2,iterations=1)]=[28,121,138]
 both=np.logical_and(binary_closing(b1,iterations=2),binary_closing(b2,iterations=2));over[both]=[45,82,68]
 canvas.paste(Image.fromarray(over),(x,y+2*H))
 draw.text((x+8,y+2*H+H-22),f'{abs(yaw)}° | IoU {inter/union:.2f} | '+('held out' if abs(yaw) in [30,60] else 'seed/other'),font=f,fill='#554640')
canvas.save(out/'Willow-Bare-Reference-Comparison.jpg',quality=95)
(out/'inferred-contours.json').write_text(json.dumps({'note':'Generated inferred bare views, shared physical scale; top-only translation, neck boundary cropped; not ground-truth video calibration.','scale':scale,'metrics':metrics},indent=2)+'\n')
print(json.dumps(metrics,indent=2))
