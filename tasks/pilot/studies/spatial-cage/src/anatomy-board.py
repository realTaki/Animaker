from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import label,binary_fill_holes,binary_erosion
D=Path(__file__).resolve().parent;S=D.parent/'study'
R=json.load(open(D/'anatomy-result.json'))
A=np.array(Image.open(D/'anatomy-baseline-actual.png').convert('RGB'));B=np.array(Image.open(D/'anatomy-actual.png').convert('RGB'))
c=json.load(open(S/'cameras.json'));r=[json.load(open(D/f).open()) for f in []]
r0=json.load(open(D/'anatomy-baseline-actual.json'));r1=json.load(open(D/'anatomy-actual.json'))
assert r0['target']==r1['target'] and r0['cameras']==r1['cameras']
def panel(a,j,i):return a[j*520:(j+1)*520,i*480:(i+1)*480]
def actual(a,i):
 v=panel(a,5,i);return (v[:,:,0]>128)&(v[:,:,2]<80)
def srcmask(a):
 r,g,b=a.astype(int).transpose(2,0,1);raw=(r-b>14)&(r>115)&(g>75)&(b>55);l,n=label(raw);z=np.bincount(l.ravel());z[0]=0;return binary_fill_holes(l==z.argmax())
def bound(a):return a&~binary_erosion(a)
font=ImageFont.truetype('/usr/share/fonts/opentype/urw-base35/NimbusSans-Regular.otf',16);bold=ImageFont.truetype('/usr/share/fonts/opentype/urw-base35/NimbusSans-Bold.otf',20)
w,h=320,347;labelw=120;head=80
img=Image.new('RGB',(labelw+w*6,head+h*4),'white');d=ImageDraw.Draw(img)
d.text((5,6),'Pilot | Local 3D anatomical fields on identical fresh CC2 carrier • actual GLTFLoader',font=bold,fill='#111')
d.text((5,32),'Source green; unchanged smooth carrier red; one local anatomy candidate blue. No optics, ear, mouth or rig.',font=font,fill='#223344')
res={}
for i,q in enumerate(c):
 a=np.array(Image.open(D/f'source-{i}.png'));m=srcmask(a);ma=actual(A,i);mb=actual(B,i)
 def score(ys,k=None):
  aa=[];bb=[]
  for y in ys:
   s=np.flatnonzero(m[y]);v=np.flatnonzero(ma[y]);u=np.flatnonzero(mb[y])
   if len(s)<18 or not len(v) or not len(u):continue
   for j in [0,-1] if k is None else [k]:aa.append(abs(s[j]-v[j]));bb.append(abs(s[j]-u[j]))
  return {'old':float(np.mean(aa)),'new':float(np.mean(bb)),'n':len(aa)}
 ys=[y for y in range(73,426,6) if not (i in (0,3) and 258<=y<=351 or i in (1,5) and 265<=y<=345)]
 res[q['id']]={'general':score(ys)}
 if i in (2,4):res[q['id']]['local']=score([300,318,326,333,339,350,404,414,421,427,435,442],-1 if i==2 else 0)
 overlay=(a*.6+255*.4).astype(np.uint8);overlay[bound(m)]=[20,175,70];overlay[bound(ma)]=[215,45,75];overlay[bound(mb)]=[30,110,235]
 for j,p in enumerate([a,panel(A,3,i),panel(B,3,i),overlay]):img.paste(Image.fromarray(p).resize((w,h),Image.Resampling.LANCZOS),(labelw+w*i,head+h*j))
 t=res[q['id']]['general'];d.text((labelw+w*i+4,57),f'{q["id"]}: {t["old"]:.1f} → {t["new"]:.1f}px',font=font,fill='#223344')
for j,t in enumerate(['Actual source','CC2 baseline','Local anatomy','Actual contour']):d.text((4,head+h*j+h//2),t,font=font,fill='#223344')
img.save(D/'anatomy-actual-board.jpg',quality=93)
(D/'anatomy-actual-mask.json').write_text(json.dumps(res,indent=2)+'\n')
# Enlarged actual same-scale lower face crops, not retouched.
z=Image.new('RGB',(6*303,3*275+45),'white');dd=ImageDraw.Draw(z);dd.text((5,5),'Actual lower-face geometry close-ups | source / CC2 base / local fields',font=bold,fill='#111')
for j,i in enumerate(range(6)):
  imgs=[np.array(Image.open(D/f'source-{i}.png')),panel(A,3,i),panel(B,3,i)]
  for k,a in enumerate(imgs):z.paste(Image.fromarray(a).crop((80,220,400,510)).resize((303,275),Image.Resampling.LANCZOS),(j*303,45+k*275))
z.save(D/'anatomy-actual-detail.jpg',quality=93)
print(res)
