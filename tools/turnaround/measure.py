"""Measure warm skin, iris and cranial silhouette in flat-colour character studies.
Canonical panel: uniform scale from crown to chin; x origin is the mid-cranium,
not an eye/face registration. Orientation assumed facing screen left. For other
palettes and asymmetric hairstyles provide manual replacements in the same JSON.
"""
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as n
ANGLES=[0,30,45,52,56,60,75,90]
def comp(mask,minsize=1):
 l,_=n.label(mask); count=np.bincount(l.ravel()); count[0]=0
 return [l==i for i in np.argsort(count)[::-1] if count[i]>=minsize]
def spans(mask,y):
 x=np.nonzero(mask[int(y)])[0];return (float(x[0]),float(x[-1])) if len(x) else (None,None)
def xyextent(m):
 y,x=np.where(m);return x.min(),y.min(),x.max(),y.max()
def panel(im,angle):
 i=ANGLES.index(angle);c=i%4;r=i//4;w=im.width;h=im.height;return im.crop((int(c*w/4),r*444,int((c+1)*w/4),r*444+390))
def measure(im):
 a=np.asarray(im.convert('RGB'),dtype=np.int16);r,g,b=a.transpose(2,0,1);yy,xx=np.indices(r.shape);H,W=r.shape
 skin=(r>228)&(g>197)&(r>g+11)&(g>b+2); f=comp(skin,600)[0]; x0,y0,x1,chin=xyextent(f)
 dark=(r<118)&(b>r+8);head=comp(dark,1000)[0];crown=np.where(head)[0].min();height=chin-crown;P={}
 fg=(abs(r-a[0,0,0])+abs(g-a[0,0,1])+abs(b-a[0,0,2]))>80
 for k,t in enumerate([.25,.35,.44,.50,.55,.59,.62,.65,.69,.74,.80,.88]):
  y=round(crown+height*t);l,h=spans(fg,y);P['outL'+str(k)]=[l,y];P['outR'+str(k)]=[h,y]
 for ylab,t in [('h10',.10),('h20',.20),('h35',.35),('h50',.50),('h69',.69),('h90',.90)]:
  y=round(crown+height*t);l,h=spans(dark,y);P[ylab+'l']=[l,y];P[ylab+'r']=[h,y]
 axis=(P['h20l'][0]+P['h20r'][0])/2;P['chin']=[np.median(np.where(f[chin])[0]),chin];P['crown']=[axis,crown]
 for k,t in enumerate([.69,.74,.79,.84,.88,.92,.955,.977]):
  y=round(crown+height*t);l,h=spans(f,y)
  if l is not None:P['jawL'+str(k)]=[l,y];P['jawR'+str(k)]=[h,y]
 # Iris lower lights have higher saturation and luminance than outer hair.
 eyes=(b>129)&(g>88)&(b>r+48)&(g>r+16)&(yy>crown+height*.50)&(yy<crown+height*.73)&(xx>=x0-3)&(xx<=x1)
 e=comp(eyes,4);e=[m for m in e if xyextent(m)[2]-xyextent(m)[0]<=W*.14 and xyextent(m)[3]-xyextent(m)[1]<height*.15]
 if e:
  one=e[0];i0=xyextent(one)
  candidates=[q for q in e[1:] if abs((xyextent(q)[0]+xyextent(q)[2])-(i0[0]+i0[2]))/2>height*.08]
  e=sorted([one]+candidates[:1],key=lambda m:xyextent(m)[0],reverse=True)
  for i,m in enumerate(e):
   l,t,h,bot=xyextent(m);tag='near' if i==0 else 'far';P[tag+'Iris']=[(l+h)/2,(t+bot)/2]
   P[tag+'IrisL']=[l,(t+bot)/2];P[tag+'IrisR']=[h,(t+bot)/2]
   cx=(l+h)/2;cy=(t+bot)/2
   hue=((b>r+35)&(g>r+6)&(g>83))|((r>165)&(b>=r-10)&(g>=r-12)&(b>=g-3))
   # Sclera and iris form one aperture. Only close tiny gaps; reject hair or background adjacent to a far eye.
   valid=hue&(yy>=cy-.095*height)&(yy<cy+.046*height)&(xx>max(x0-1,cx-height*.13))&(xx<min(x1+1,cx+height*.15))
   conn=comp(n.binary_closing(valid,iterations=1)|m,5)
   for group in conn:
    if not (group&m).any():continue
    L,T,R,B=xyextent(group)
    if R-L>height*.22 or B-T>height*.115:break
    pix=np.where(group)
    P[tag+'ApertureL']=[L,float(np.median(pix[0][pix[1]<=L+2]))]
    P[tag+'ApertureR']=[R,float(np.median(pix[0][pix[1]>=R-2]))]
    P[tag+'ApertureTop']=[float(np.median(pix[1][pix[0]<=T+1])),T]
    P[tag+'ApertureLow']=[float(np.median(pix[1][pix[0]>=B-1])),B]
    for j,v in enumerate((.18,.38,.62,.82)):
     ray=L+(R-L)*v;lys=pix[0][abs(pix[1]-ray)<1.1]
     if len(lys):P[tag+'upper'+str(j)]=[ray,lys.min()];P[tag+'lower'+str(j)]=[ray,lys.max()]
    break
 # Sample the visible forehead opening, working from hair toward the cheek.
 # Ambiguous x positions (no visible warm patch above the eye) are omitted.
 if 'nearIris' in P:
  axis=LX=P['nearIris'][0]
  for i,dt in enumerate([-.19,-.145,-.11,-.075,-.045,0,.04,.075,.115]):
   x=int(axis+dt*height)
   if x<2 or x>=W-2:continue
   hits=np.where(f[:,x])[0];hits=hits[(hits>crown+.22*height)&(hits<crown+.65*height)]
   if len(hits):P['hairline'+str(i)]=[x,float(hits[0])]
  closest='hairline4' if 'hairline4' in P else 'hairline5'
  if closest in P:P['fringe']=P[closest]
 # Record the *visible left edge* where the nose actually meets its background;
 # an interior shaded nose is not the same anatomical or drawing observation.
 for j,t in enumerate([.652,.675,.70,.719,.735,.747,.764,.78,.805,.82]):
  y=round(crown+height*t);l,h=spans(f,y)
  if l is not None:P['bridge'+str(j)]=[l,y]
 # Visible ear: ear's separate patch even when the rim is cropped by hair.
 region=skin&(xx>x1+2)&(yy>crown+.50*height)&(yy<crown+.82*height)
 em=comp(region,30)
 if em:
  l,t,h,bot=xyextent(em[0]);P['earEdge']=[h,(t+bot)/2];P['earIn']=[l,(t+bot)/2]
 # Mouth ink lies inside the pale-skin component: reject exterior hair/neck.
 filled=n.binary_fill_holes(f);dense=n.binary_dilation(f,iterations=2);mx,my=P['chin']
 lips=(r<184)&(b<160)&dense&(yy>crown+.82*height)&(yy<crown+.91*height)&(np.abs(xx-mx)<height*.14)
 lips&=n.binary_fill_holes(n.binary_closing(f,iterations=3))
 ms=comp(lips,2)
 if ms:
  mm=ms[0]
  for q in ms[1:]:
   if abs(xyextent(q)[1]-xyextent(mm)[1])<3 and abs(xyextent(q)[0]-xyextent(mm)[0])<height*.11:mm|=q
  l,t,h,bot=xyextent(mm);P['mouth']=[(l+h)/2,(t+bot)/2]
 # Use the mid-face tint for interior nose strokes; use the foremost skin pixel where the nose is a silhouette.
 n0=round(crown+height*.70);n1=round(crown+height*.81)
 front=[(spans(f,y)[0],y) for y in range(n0,n1) if spans(f,y)[0] is not None]
 xx0,yy0=min(front)
 # Near-frontal tip tint is a small warm patch surrounded by pale face pixels.
 pink=(r>198)&(r>g+31)&(r>b+33)&(yy>=n0)&(yy<=n1)&filled
 nc=comp(pink,3);nc=[m for m in nc if xyextent(m)[2]-xyextent(m)[0]<height*.095 and xyextent(m)[3]-xyextent(m)[1]<height*.09]
 guess=P['mouth'][0]+.7*(P['mouth'][0]-P['chin'][0]) if 'mouth' in P else P['chin'][0]
 nc=[m for m in nc if abs((xyextent(m)[0]+xyextent(m)[2])/2-guess)<height*.072]
 if nc:
  l,t,h,bb=xyextent(nc[0]);P['nose']=[(l+h)/2,(t+bb)/2]
 elif front:P['nose']=[xx0,yy0]
 return {k:[round(float(x),3),round(float(y),3)] for k,(x,y) in P.items()}
if __name__=='__main__':
 import argparse
 arg=argparse.ArgumentParser();arg.add_argument('inputs',type=Path);arg.add_argument('out',type=Path);arg.add_argument('--angles',help='comma-separated camera bearings, e.g. 0,23,40,43,50,64,82,90');a=arg.parse_args()
 if a.inputs.is_dir() and a.angles:views={int(k):Image.open(a.inputs/(k+'.png')) for k in a.angles.split(',')}
 elif a.inputs.is_dir():views={int(p.stem):Image.open(p) for p in a.inputs.glob('*.png') if p.stem.lstrip('-').isdigit() and int(p.stem)>=0}
 else:views={x:panel(Image.open(a.inputs),x) for x in ANGLES}
 obj={k:measure(v) for k,v in views.items()};a.out.write_text(json.dumps(obj,indent=1)+'\n')
 for k,p in sorted(obj.items()):print(k,{key:p.get(key) for key in ['crown','chin','nearIris','farIris','mouth','earEdge']})
