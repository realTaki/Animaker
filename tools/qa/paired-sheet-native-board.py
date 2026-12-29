"""Source-safe actual prior authored candidate wire/readback board, not source likeness."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
from PIL import Image,ImageDraw,ImageFont
repo,run,out=map(Path,sys.argv[1:]);sys.path.insert(0,str(repo/'base/qa'))
from posed_glb import PosedGLB
from render_views import Camera,draw
result=json.load(open(run/'result-source-safe.json'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
W=1140;H=940;im=Image.new('RGB',(W,H),'#f7f3ed');d=ImageDraw.Draw(im)
try:
 f=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',24);ft=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',16)
except OSError:
 f=ImageFont.load_default(size=24);ft=ImageFont.load_default(size=16)
d.text((18,14),'Actual e21 observed-control hair sheets | exact native replay and sample-row selection',font=f,fill='#23384a')
d.text((18,50),'Three previous authored B locks, not source geometry. Source art/contact gate was negative. No new fit.',font=ft,fill='#324a5c')
for k,row in enumerate(result['locks']):
 n=row['name'];full=run/(n+'-full.glb');reduced=run/(n+'-adaptive.glb')
 assert sha(full)==row['nativeFullReadback']['glbSHA'] and sha(reduced)==row['nativeAdaptiveReadback']['glbSHA']
 p=PosedGLB(full).parts();P=p[0].points
 span=float(max(np.ptp(P,axis=0))*1.22);c=Camera((P.max(0)+P.min(0))/2,span,yaw=37,pitch=4,size=(330,340))
 x=20+k*375
 d.text((x,89),f"{n} | exact P/I",font=ft,fill='#23384a')
 for i,path in enumerate([full,reduced]):
  pp=PosedGLB(path).parts();a=draw(pp,c,passes=('clay','wire'))
  clay=np.asarray(a['clay']).copy();wire=np.asarray(a['wire'])
  if wire.ndim==2:
   mask=wire<128 if wire.dtype!=bool else wire
  else:
   mask=(wire[:,:,:3].min(2)<128)
  # draw() returns black-wire white image; only overlay actual visible edge pixels.
  clay[mask]=[44,71,88]
  im.paste(Image.fromarray(clay),(x,117+i*390))
  nrow=16 if i==0 else row['adaptiveRetainedRows'];T=row['fullTopology']['T']if i==0 else row['adaptiveTopology']['T']
  d.text((x,451+i*390),f'{["Exact replay","Common sampled rows"][i]}: {nrow}/16 rows | {T}T',font=ft,fill='#23384a')
  if i==1:d.text((x,476+i*390),f"Sample error {row['adaptiveActualMaxSampleDeltaM']*1000:.3f} mm",font=ft,fill='#23384a')
d.text((20,910),'Named shared ridge: same exact boundary after one explicit 1 mm edit; outer rails fixed. C0 only, no rig/whole-context gate.',font=ft,fill='#324a5c')
im.save(out,quality=92,subsampling=0)
print(sha(out))
