"""Actual frozen stock native comparisons and byte-size receipts; no score change."""
from pathlib import Path
import json
import numpy as np
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).parent;J=lambda f:json.load(open(D/f));r=J('result.json')
font='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';bold='/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf'
def F(n,b=False):return ImageFont.truetype(bold if b else font,n)
def txt(d,p,s,n=18,b=False,c='#172a39'):d.text(p,s,font=F(n,b),fill=c)
def img(frame,n):
 a=np.load(D/'held-render'/f'{frame}.npz')['color'][:,:,:3];return Image.fromarray(a).resize((n,n),Image.Resampling.LANCZOS)
n=278;P=24;W=4*(n+7)+2*P;H=2*(n+125)+160
a=Image.new('RGB',(W,H),'#f5f7fa');d=ImageDraw.Draw(a)
txt(d,(P,15),'Lossless native index width: actual original versus compact',35,True)
txt(d,(P,61),'Same real role, source geometry/rig/animation and native camera; only 32-bit indices safely narrowed to 16-bit.',22)
for i,role in enumerate(('Pilot','Willow')):
 rr=r['roles'][role];y=136+i*(n+125);rows=r['actualHeldRows'][role]
 txt(d,(P,y-30),f"{role}   {rr['actualOriginalFileBytes']/1e6:.3f} -> {rr['actualCandidateFileBytes']/1e6:.3f} MB  |  -{100*rr['actualFileReductionFraction']:.3f}% original file",24,True)
 for j,k in enumerate([0,2]):
   x=rows[k];ii=2*j
   for m,arm in enumerate(['Source','Compact']):
    xx=P+(ii+m)*(n+7);a.paste(img(x['actualSourceFrame']if m==0 else x['actualCandidateFrame'],n),(xx,y+10))
    txt(d,(xx,y+n+13),x['actualCase']['id']+' / '+arm,18,True)
 txt(d,(P,y+n+44),f"Real loader index bytes {rr['actualNativeSourceLoadedIndexBufferBytes']:,} -> {rr['actualNativeCandidateLoadedIndexBufferBytes']:,}; paired RGBA and full native vertex world hashes exact.",18)
txt(d,(P,H-59),f"Strict method {r['passed']}/{r['total']}; original Three-Live validation errors unchanged.",22,True)
txt(d,(P,H-31),'Not geometry LOD or GPU performance measurement.',18)
a.save(D/'actual-index-width-compact.jpg',quality=95,subsampling=0)
n=172;W=7*(n+5)+2*P;H=2*2*(n+34)+130
a=Image.new('RGB',(W,H),'#f5f7fa');d=ImageDraw.Draw(a)
txt(d,(P,15),'Actual native source / compact across 14 fixed pose-camera states',30,True)
txt(d,(P,53),'Native rig and face/vertex identities held constant; all source/B renders were separately read by stock GLTFLoader.',19)
for ii,role in enumerate(('Pilot','Willow')):
 rows=r['actualHeldRows'][role]
 for j,x in enumerate(rows):
  xx=P+j*(n+5)
  for k,arm in enumerate(('source','compact')):
   y=87+(ii*2+k)*(n+34)
   txt(d,(xx,y),x['actualCase']['id']+' / '+arm,15,True)
   a.paste(img(x['actualSourceFrame']if k==0 else x['actualCandidateFrame'],n),(xx,y+20))
txt(d,(P,H-25),'Actual complete stock capture: 28 separate native images / 14 comparisons. No composite-mesh inference.',18)
a.save(D/'actual-index-width-all.jpg',quality=93,subsampling=0)
