"""Presentation-only actual native rendered frames and frozen cache score receipt."""
from source import *
from PIL import Image,ImageDraw,ImageFont
R0=J(D/'result.json')
FONT='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';BOLD='/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf'
def f(n,b=False):return ImageFont.truetype(BOLD if b else FONT,n)
def panel(id):
 with np.load(D/'held-render'/f'{id}.npz')as z:return z['color'][:,:,:3]
BG='#f4f6f8';INK='#142b3b';MUTED='#405a68';A='#7795aa';B='#157b75';FAIL='#ae493c'
W,H0=1340,1145;im=Image.new('RGB',(W,H0),BG);d=ImageDraw.Draw(im)
d.text((30,22),'Native triangle order | exact faces, different cache locality',font=f(34,True),fill=INK)
d.text((32,68),f'Actual opaque original/B standard native renders | strict {R0["passed"]}/{R0["total"]} | CPU cache simulation, not GPU speed',font=f(20),fill=MUTED)
d.text((34,120),'Source A',font=f(20,True),fill=INK);d.text((280,120),'Ordered B',font=f(20,True),fill=INK)
d.text((535,120),'Modeled misses / triangle (ACMR)',font=f(20,True),fill=INK)
d.text((1040,120),'Measured role result',font=f(20,True),fill=INK)
for i,(role,r) in enumerate(R0['roles'].items()):
 y=151+i*238;d.rounded_rectangle((20,y,1320,y+225),radius=12,fill='#ffffff',outline='#dce5e9')
 # Show actual worst changed native case, otherwise fixed first native rest.
 cases=r['actualCases'];c=max(cases,key=lambda x:x['actualRGBAChangedPixels'])
 for xx,k in ((30,'sourceFrame'),(276,'candidateFrame')):
  a=Image.fromarray(panel(c[k]));a=a.resize((210,210),Image.Resampling.LANCZOS);im.paste(a,(xx,y+7))
 d.text((540,y+9),role+f'   {r["actualOriginalT"]:,}T',font=f(21,True),fill=INK)
 for j,k in enumerate(('LRU8','LRU16','LRU32','FIFO16')):
  yy=y+46+j*39;a=r['actualACMRA'][k];b=r['actualACMRB'][k];w=285/2.75
  d.text((540,yy),k,font=f(15,True if k=='LRU16' else False),fill=INK)
  d.rectangle((629,yy,629+int(w*a),yy+11),fill=A)
  d.rectangle((629,yy+14,629+int(w*b),yy+25),fill=B)
  d.text((924,yy+2),f'{a:.3f}->{b:.3f}',font=f(15),fill=INK)
 gain=r['actualLRU16ReductionFraction']*100
 d.text((1045,y+14),f'{gain:.2f}% fewer LRU16',font=f(18,True),fill=B if gain>=20 else FAIL)
 d.text((1045,y+43),'20% locked target',font=f(16),fill=MUTED)
 d.text((1045,y+83),f'{sum(x["actualRGBAChangedPixels"]==0 for x in cases)}/5 RGBA exact',font=f(18,True),fill=INK)
 d.text((1045,y+113),f'{c["actualRGBAChangedPixels"]:,} changed px max',font=f(16),fill=INK)
 d.text((1045,y+147),f'{r["actualRoleReorderWallSeconds"]:.3f}s build',font=f(16),fill=MUTED)
 d.text((1045,y+179),'Case '+c['id'],font=f(16),fill=MUTED)
d.text((29,H0-35),'Gray-blue = A original  |  Teal = B reordered only  |  Whole file bytes and all original oriented facets identical after inverse mapping.',font=f(17),fill=MUTED)
im.save(D/'actual-cache-comparison-board.jpg',quality=93)
# Full exact capture contact sheet; no additional render.
cols=5;tile=225;wh=(2*cols*tile,4*(tile+57)+85);g=Image.new('RGB',wh,BG);gd=ImageDraw.Draw(g)
gd.text((20,18),'All 20 frozen native source/candidate poses | actual raw ordinary RGB',font=f(28,True),fill=INK)
for j,(role,r)in enumerate(R0['roles'].items()):
 y=72+j*(tile+57)
 for i,c in enumerate(r['actualCases']):
  for arm,k in enumerate(('sourceFrame','candidateFrame')):
   xx=(2*i+arm)*tile;g.paste(Image.fromarray(panel(c[k])).resize((tile,tile),Image.Resampling.LANCZOS),(xx,y+35))
   gd.text((xx+5,y+2),f'{c["id"]} {"A"if arm==0 else "B"}',font=f(15,True),fill=INK)
  gd.text((2*i*tile+5,y+tile+36),f'{c["actualRGBAChangedPixels"]} changed RGBA px',font=f(15),fill=MUTED)
g.save(D/'actual-native-all-poses.jpg',quality=87)
print(S(D/'actual-cache-comparison-board.jpg'),S(D/'actual-native-all-poses.jpg'))
