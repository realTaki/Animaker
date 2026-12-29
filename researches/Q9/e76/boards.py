from source import *
from PIL import Image,ImageDraw,ImageFont
r=J(D/'result.json');F='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';B='/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf'
def f(n,b=False):return ImageFont.truetype(B if b else F,n)
def img(id,a):
 with np.load(D/'held-render'/f'Willow-{a}-{id}.npz')as z:return z['color'][:,:,:3]
def vis(id,a,k):
 with np.load(D/'private-evaluation'/f'{id}-visual.npz')as z:return z[a+k]
W,H=1340,1010;im=Image.new('RGB',(W,H),'#f4f6f8');d=ImageDraw.Draw(im);ink='#153141';mut='#516b77';teal='#187d74';navy='#738eae';bad='#ad4438'
d.text((20,16),'Expression-aware head LOD | real native source, matched triangle budget',font=f(32,True),fill=ink)
d.text((21,57),'Both candidates preserve source aperture and 4 native morphs; strict physical reject, comparative 2/4.',font=f(20),fill=ink)
x0=20;tile=255;gap=8
for i,(a,label) in enumerate((('T','Source 24,384T'),('A','A neutral QEM 18,000T'),('B','B expression QEM 18,000T'))):
 x=x0+i*(tile+gap);d.text((x,96),label,font=f(19,True),fill=ink)
 for j,(pic,h)in enumerate(((img('held-explicit-mix',a),'Actual stock held blend'),(vis('held-ClosedSmile',a,'clay'),'Actual isolated skin clay'),(vis('held-ClosedSmile',a,'wire'),'Actual projected wire (x-ray)'))):
  y=124+j*287;d.text((x,y),h,font=f(16),fill=mut);im.paste(Image.fromarray(pic).resize((tile,tile),Image.Resampling.LANCZOS),(x,y+20))
X=826;d.rounded_rectangle((815,99,1324,969),radius=14,fill='#ffffff',outline='#d8e2e8')
d.text((X,115),'Actual held local shape RMS (mm)',font=f(22,True),fill=ink)
d.text((X,151),'A neutral  |  B expression-aware',font=f(18),fill=mut)
rows=[u for u in r['actualRows']if u['held']]
labels=['ClosedSmile .72','CalmGaze .63','Actual control mix','Native closed smile','Native calm','Native blink','Turn + smile']
maxr=.04;px=205/maxr
for j,(z,label)in enumerate(zip(rows,labels)):
 y=190+j*48;aa=z['arms']['A']['activeActualSourceToCandidate']['RMSmm'];bb=z['arms']['B']['activeActualSourceToCandidate']['RMSmm'];d.text((X,y),label,font=f(15),fill=ink)
 d.rectangle((1010,y,1010+aa*px,y+12),fill=navy);d.rectangle((1010,y+15,1010+bb*px,y+27),fill=teal)
 d.text((1224,y+3),f'{aa:.3f}',font=f(13),fill=ink);d.text((1224,y+15),f'{bb:.3f}',font=f(13),fill=teal)
a=r['arms']['A'];b=r['arms']['B'];av=a['actualHeldActiveSourceDirectedMeanRMSmm'];bv=b['actualHeldActiveSourceDirectedMeanRMSmm']
d.text((X,540),f'Mean active: {av:.5f} -> {bv:.5f}',font=f(21,True),fill=ink)
d.text((X,574),f'{100*(1-bv/av):.2f}% relative; {av-bv:.5f}mm absolute',font=f(18),fill=teal)
d.text((X,600),'Misses locked absolute .05mm gain',font=f(18,True),fill=bad)
d.text((X,650),'Actual strict source-related contact',font=f(21,True),fill=ink)
d.text((X,688),f'Unsupported new pairs: {a["actualAllStateUnsupportedNewPairOccurrences"]} / {b["actualAllStateUnsupportedNewPairOccurrences"]}',font=f(18,True),fill=bad)
d.text((X,719),f'Unresolved ambiguous: {a["actualAllStateUnresolvedAmbiguousPairOccurrences"]:,} / {b["actualAllStateUnresolvedAmbiguousPairOccurrences"]:,}',font=f(18,True),fill=bad)
d.text((X,753),f'All masks min IoU {a["actualAllStateMinimumMaskIoU"]:.6f} / {b["actualAllStateMinimumMaskIoU"]:.6f}',font=f(17),fill=ink)
d.text((X,789),'A/B absolute 4/5 each; B relative 2/4.',font=f(18,True),fill=ink)
d.text((X,826),'Both strict reject despite similar appearance.',font=f(18),fill=bad)
d.text((X,867),'Source untextured. No UV chart, whole art,',font=f(17),fill=mut)
d.text((X,890),'file compression or continuous contact claim.',font=f(17),fill=mut)
d.text((X,930),'Actual source and candidate native views only.',font=f(17,True),fill=ink)
im.save(D/'actual-expression-lod-board.jpg',quality=95,subsampling=0)
# 30 real stock images, 10 state columns, grouped in two bands.
tile=188;W=5*3*(tile+3)+35;H=2*(tile+65)+105
a0=Image.new('RGB',(W,H),'#f4f6f8');dd=ImageDraw.Draw(a0)
dd.text((18,16),'All 30 actual ordinary native stock captures | original / A / B',font=f(29,True),fill=ink)
for j,z in enumerate(r['actualRows']):
 line,col=divmod(j,5);x=15+col*3*(tile+3);y=80+line*(tile+65)
 dd.text((x,y),z['id'],font=f(18,True),fill=ink)
 for k,a in enumerate('TAB'):
  xx=x+k*(tile+3);a0.paste(Image.fromarray(img(z['id'],a)).resize((tile,tile),Image.Resampling.LANCZOS),(xx,y+22));dd.text((xx,y+tile+25),a,font=f(16,True),fill=ink)
a0.save(D/'actual-expression-all-stock.jpg',quality=89)
print(S(D/'actual-expression-lod-board.jpg'),S(D/'actual-expression-all-stock.jpg'))
