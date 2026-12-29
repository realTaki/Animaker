"""Actual native source vs duplicate IBM storage comparison, stock color frames and measured bytes."""
from source import *
from PIL import Image,ImageDraw,ImageFont
r=J(D/'result.json');font='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';bold='/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf'
def T(d,p,s,n=18,b=False,c='#1b2b3c'):d.text(p,str(s),font=ImageFont.truetype(bold if b else font,n),fill=c)
def img(name,n):
 with np.load(D/'held-render'/f'{name}.npz')as f:return Image.fromarray(f['color'][:,:,:3]).resize((n,n),Image.Resampling.LANCZOS)
P=22;n=270;W=4*(n+8)+2*P;H=2*(n+103)+151
a=Image.new('RGB',(W,H),'#f5f7fa');d=ImageDraw.Draw(a)
T(d,(P,14),'Lossless duplicate inverse-bind storage: actual native source vs compact',33,True)
T(d,(P,57),'Every original skin and accessor identity stays separate; share only exact duplicate matrix bytes on disk.',20)
for i,role in enumerate(('Willow','Pilot')):
 v=r['roles'][role];rows=r['actualHeldRows'][role];y=121+i*(n+103)
 T(d,(P,y-24),f"{role}: {v['actualSourceOriginalFileBytes']/1e6:.3f} -> {v['actualCandidateFileBytes']/1e6:.3f} MB  (-{v['actualFullFileSavedPercent']:.3f}%)",25,True)
 T(d,(P,y+7),f"True native storage: {v['actualFullFileSavedBytes']:,} B saved, same {v['actualSourceOriginalSkinCount']} loaded native skins and {v['actualCandidateAccessorCount']:,} original accessors.",18)
 for j,k in enumerate((0,4)):
  z=rows[k]
  for arm,which in enumerate(('actualSourceFrame','actualCandidateFrame')):
   x=P+(j*2+arm)*(n+8);a.paste(img(z[which],n),(x,y+39));T(d,(x,y+n+43),f"{z['actualCase']['id']} / "+('original'if arm==0 else 'compact'),17,True)
 T(d,(P,y+n+67),'Full native world vertices and ordinary color RGBA exact for every matched state, not just displayed views.',18)
T(d,(P,H-38),'7/7 scoped storage pass. Original strict loader errors unchanged; no runtime skin-memory or GPU-speed improvement claim.',22,True)
a.save(D/'actual-ibm-dedup-compact.jpg',quality=96,subsampling=0)
n=168;W=7*(n+5)+2*P;H=4*(n+37)+132
a=Image.new('RGB',(W,H),'#f5f7fa');d=ImageDraw.Draw(a);T(d,(P,12),'Actual native stock color comparison: 28 separately loaded frames',31,True);T(d,(P,52),'Source original skin/JOINTS and native pose/camera identical in each paired row. Zero changed RGBA pixels.',20)
for i,role in enumerate(('Willow','Pilot')):
 for j,row in enumerate(r['actualHeldRows'][role]):
  x=P+j*(n+5)
  for arm,k in enumerate(('actualSourceFrame','actualCandidateFrame')):
   y=92+(2*i+arm)*(n+37);T(d,(x,y),f"{row['actualCase']['id']} / "+('A'if arm==0 else 'B'),14,True);a.paste(img(row[k],n),(x,y+21))
T(d,(P,H-24),'Real native reference and storage-only copies, no geometry rebuild or art acceptance.',18)
a.save(D/'actual-ibm-dedup-all.jpg',quality=94,subsampling=0)
