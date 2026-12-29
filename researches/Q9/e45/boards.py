"""Actual frozen source masks and standard GLTFLoader RGB/clay/wire; reporting-only."""
from pathlib import Path
import json
import numpy as np
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).parent
J=lambda f:json.load(open(D/f))
result=J('final-result.json');fit=J('fit-result.json');diag=J('residual-diagnostic.json')
font='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';bold='/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf'
def F(n,b=False):return ImageFont.truetype(bold if b else font,n)
def panel(arm,k,mode,n):
 a=np.load(D/'held-render'/f'{arm}-{k}.npz')[mode][:,:,:3];return Image.fromarray(a).resize((n,n),Image.Resampling.LANCZOS)
def caption(d,p,s,n=18,color='#142737',b=False):d.text(p,s,font=F(n,b),fill=color)
arms=['Target','A','B'];labels=['Native author Highheels','A: native Heels scale','B: 3-function basis']
names={'front':'Front','oblique':'Oblique +45/+15','back-oblique':'Rear +135/-10','other-side':'Opposite side','plantar':'Plantar','combined-native':'Native combined pose'}
# Compact multi-angle actual color, clay and wire.
n=252;pad=25;row=282;W=3*n+2*pad+16;H=179+4*row+55
im=Image.new('RGB',(W,H),'#f5f7fa');d=ImageDraw.Draw(im)
caption(d,(pad,18),'Real native heel shape: function reuse',30,b=True)
caption(d,(pad,58),'SiroinoSotai PC / actual withheld Highheels author shape / 16,704 triangles',18)
caption(d,(pad,87),'Matched 33 proposals per arm; B selected no front/rear correction.',18)
for j,l in enumerate(labels):caption(d,(pad+j*(n+8),129),l,20,b=True)
for i,(k,m) in enumerate([('other-side','color'),('oblique','clay'),('other-side','wire'),('combined-native','color')]):
 y=179+i*row;caption(d,(pad,y-22),names[k]+' / '+m,17)
 for j,a in enumerate(arms):
  x=pad+j*(n+8);im.paste(panel(a,k,m,n),(x,y))
caption(d,(pad,H-52),'True left-foot RMS A 3.520 -> B 3.505 mm; B heel P95 12.591 mm.',18,b=True)
caption(d,(pad,H-27),'Strict 4/7 REJECT; all tested exact source-relative contacts zero; no promotion.',17)
im.save(D/'actual-highheels-compact.jpg',quality=95,subsampling=0)
# All fixed held cases, native color/clay/wire, compact grid across actual native views.
n=180;pad=20;W=3*3*(n+4)+2*pad;row=n+29;H=108+len(names)*row+38
im=Image.new('RGB',(W,H),'#f5f7fa');d=ImageDraw.Draw(im);caption(d,(pad,14),'Actual standard glTF consumer, same cameras / original native skin / all six states',32,b=True)
caption(d,(pad,53),'No invented heel target. Original 98 native morphs preserved; one additional real P/N function.',19)
for j,m in enumerate(['color','clay','wire']):
 for a,l in enumerate(['Author source','A','B']):caption(d,(pad+(3*j+a)*(n+4),87),m+' / '+l,17,b=True)
for i,k in enumerate(names):
 y=108+i*row;caption(d,(pad,y-1),names[k],17)
 for j,m in enumerate(['color','clay','wire']):
  for a,arm in enumerate(arms):im.paste(panel(arm,k,m,n),(pad+(3*j+a)*(n+4),y+20))
caption(d,(pad,H-29),'Actual 18 independent native captures, all 9,807 raw vertices: direct native readback max 0.0000991 mm.',19)
im.save(D/'actual-highheels-all.jpg',quality=92,subsampling=0)
# Exact captured camera on source/candidates, plus true projected source vertex.
n=420;pad=20;W=3*(n+6)+2*pad;H=n+188
im=Image.new('RGB',(W,H),'#f5f7fa');d=ImageDraw.Draw(im);caption(d,(pad,14),'Largest real corresponding native vertex discrepancy: heel region',29,b=True)
caption(d,(pad,52),'Source/candidates at actual opposite-side fixed camera; projected markers may be occluded.',19)
for j,a in enumerate(arms):
 x=pad+j*(n+6);caption(d,(x,94),labels[j],19,b=True);im.paste(panel(a,'other-side','clay',n),(x,120))
 xx,yy=diag['actualOrthographicCapturedCameraProjectionAtMaxResidual'][a]['xy'];xp=x+xx*n/480;yp=120+yy*n/480
 d.ellipse((xp-9,yp-9,xp+9,yp+9),outline='#d13742',width=3);d.line((xp-14,yp,xp+14,yp),fill='#d13742',width=2);d.line((xp,yp-14,xp,yp+14),fill='#d13742',width=2)
caption(d,(pad,H-59),f"Original native vertex ID {diag['actualMaximumErrorOriginalSourcePhysicalVertexID']}; B actual 3D error {diag['actualBMaximumErrorMm']:.3f} mm; heel accounts for {100*diag['actualSquaredErrorFractionByNativeRestRegion']['heelZle0']:.1f}% of left-foot squared error.",20,b=True)
caption(d,(pad,H-31),'Projected markers indicate actual corresponding vertex coordinates, not asserted visible image landmarks.',17)
im.save(D/'actual-highheels-residual.jpg',quality=96,subsampling=0)
# Held mask exact overlap: dark common, orange target only, blue candidate only. Original actual isolated native ROI.
n=228;p=20;W=5*(n+4)+p*2;H=2*(n+45)+130
im=Image.new('RGB',(W,H),'#f5f7fa');d=ImageDraw.Draw(im);caption(d,(p,16),'Five frozen held actual native source silhouette masks',28,b=True);caption(d,(p,49),'Dark = common; orange = true author only; blue = approximation only. Isolated anatomical left foot, not full body.',18)
for i,a in enumerate('AB'):
 y=110+i*(n+45);caption(d,(p,y-26),('A: scalar native Heels'if a=='A'else'B: three-function basis'),21,b=True)
 for j,v in enumerate(result['actualHeldMasks']):
  k=v['actualHeldCamera']['id'];x=p+j*(n+4);f=np.load(D/'private-held'/f'held-{k}.npz');t=f['target'];g=f[a];ar=np.full((*t.shape,3),250,np.uint8);ar[t&g]=[57,76,90];ar[t&~g]=[242,125,47];ar[g&~t]=[48,139,190];im.paste(Image.fromarray(ar).resize((n,n),Image.Resampling.NEAREST),(x,y))
  caption(d,(x,y+n+4),f"{k}: {100*v['arms'][a]['actualHeldROIVisibleIoU']:.2f}%",18)
im.save(D/'actual-highheels-held-masks.png')
