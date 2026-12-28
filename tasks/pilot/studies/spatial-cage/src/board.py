import json,numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import label,binary_fill_holes,binary_erosion
from pathlib import Path
D=Path(__file__).resolve().parent;S=D.parent/'study'
old=np.array(Image.open(S/'baseline-actual.png').convert('RGB'));new=np.array(Image.open(D/'candidate-actual.png').convert('RGB'));data=np.load(D/'candidate.npz'); P=data['controls'];Q=data['quads']
cams=json.load(open(S/'cameras.json'))
r=json.load(open(D/'candidate-actual.json'));print(r['target'],r['sourceSha256'],r['meshes'])
assert np.max(np.abs(np.array(r['target'])-[0,1.554,-.006]))<1e-7
ww=320;hh=347;rows=5;head=80;labelw=130
B=Image.new('RGB',(labelw+ww*6,head+hh*rows),'white');draw=ImageDraw.Draw(B)
font=ImageFont.truetype('/usr/share/fonts/opentype/urw-base35/NimbusSans-Regular.otf',16);bold=ImageFont.truetype('/usr/share/fonts/opentype/urw-base35/NimbusSans-Bold.otf',20)
draw.text((6,5),'Pilot | Fresh spatial quad-cage carrier • original source/common registered cameras',fill='#111',font=bold)
draw.text((6,33),'All geometry is an independent trial; no eyes, ears or mouth fitted. Green source, blue new physical silhouette.',fill='#334455',font=font)
labels=['Source','Old clay','New clay','New x-ray cage','Actual contour']
def panel(a,j,i):return a[j*520:(j+1)*520,i*480:(i+1)*480]
def source_mask(a):
  r,g,b=a.astype(int).transpose(2,0,1);raw=(r-b>14)&(r>115)&(g>75)&(b>55);l,n=label(raw);c=np.bincount(l.ravel());c[0]=0;return binary_fill_holes(l==c.argmax())
def bnd(a):return a&~binary_erosion(a)
metrics={}
for i,q in enumerate(cams):
 src=np.array(Image.open(D/f'source-{i}.png'));m=source_mask(src);actual=panel(new,5,i);k=(actual[...,0]>128)&(actual[...,2]<80)
 fitreg=[]
 for y in range(73,426,6):
  if i in (0,3) and 258<=y<=351:continue
  if i in (1,5) and 265<=y<=345:continue
  a=np.flatnonzero(m[y]);b=np.flatnonzero(k[y])
  if len(a)>18 and len(b)>0:fitreg+= [abs(a[0]-b[0]),abs(a[-1]-b[-1])]
 metrics[q['id']]={'actualStockMAEPx':float(np.mean(fitreg)),'count':len(fitreg)}
 a=np.deg2rad(q['yaw']);p=np.c_[240+362*(np.cos(a)*P[:,0]-np.sin(a)*P[:,2]),429-362*P[:,1]]
 wire=Image.fromarray(panel(new,3,i));dr=ImageDraw.Draw(wire)
 for f in Q:
  v=p[np.r_[f,f[0]]];dr.line([tuple(x) for x in v],fill='#24486a',width=1)
 overlay=(src*.60+255*.4).astype(np.uint8);overlay[bnd(m)]=[20,185,70];overlay[bnd(k)]=[34,105,245]
 imgs=[Image.fromarray(src),Image.fromarray(panel(old,3,i)),Image.fromarray(panel(new,3,i)),wire,Image.fromarray(overlay)]
 draw.text((labelw+i*ww+4,57),f'{q["id"]}  {metrics[q["id"]]["actualStockMAEPx"]:.1f}px',font=font,fill='#223346')
 for j,img in enumerate(imgs):
  B.paste(img.resize((ww,hh),Image.Resampling.LANCZOS),(labelw+i*ww,head+j*hh))
for j,s in enumerate(labels):draw.text((7,head+j*hh+hh//2),s,font=font,fill='#223344')
B.save(D/'actual-board.jpg',quality=92)
(D/'actual-mask-metrics.json').write_text(json.dumps(metrics,indent=2))
print(metrics)
