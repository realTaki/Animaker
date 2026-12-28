"""Visible near-cheek lock on true left/right profiles and far-cheek holes.

All coordinates use one fixed crown scale, 205 pixels per head height. The
profile's anterior skin edge is recorded separately so a different cranium
origin cannot masquerade as a shift of the hair. In a three-quarter shot,
background inside a row's actual foreground span is an observed opening;
neither iris nor white shirt are counted as air. Colour classes are Pilot's,
not general foreground segmentation for arbitrary characters.
"""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from base.fit.visible_handles import registered_box,read_box

def capture(im,h,mirror):
    rgb=read_box(im,registered_box(im,h,205,(115,4),(230,248))).astype(float)
    return rgb[:,::-1] if mirror else rgb
def labels(rgb):
    r,g,b=rgb.transpose(2,0,1);bg=np.linalg.norm(rgb-rgb[:3].mean(axis=(0,1)),axis=2)<36
    skin=(r>145)&(r>g+6)&(g>b+2)
    hair=(r<143)&(g<146)&(b>r+2)&~bg
    return bg,skin,hair
def runs(m):
    pad=np.diff(np.r_[False,m,False].astype(int))
    return list(zip(np.where(pad==1)[0],np.where(pad==-1)[0]))
def profile(rgb):
    bg,skin,hair=labels(rgb);obs=[]
    for y in range(155,200,2):
        intervals=runs(nd.binary_closing(hair[y],iterations=1))
        forehead=[aa for aa,end in runs(nd.binary_closing(skin[y],iterations=2)) if end-aa>=11]
        if not forehead:continue
        face=forehead[0]
        locks=[(a,b) for a,b in intervals if a>face+10 and 14<=b-a<=55 and skin[y,max(0,a-6):a+1].any() and skin[y,b:min(len(skin[y]),b+9)].any()]
        if not locks:continue
        a,b=locks[0];obs.append((y,face,a,b))
    if len(obs)<10:raise ValueError('No reliable near-side lock bounded by skin')
    ar=np.array(obs)
    return dict(rows=len(obs),faceToLockPx=float(np.median(ar[:,2]-ar[:,1])),
        relativeEndPx=float(np.median(ar[:,3]-ar[:,1])),widthPx=float(np.median(ar[:,3]-ar[:,2])),
        byRow=[list(map(int,row)) for row in obs])
def holes(rgb):
    bg,skin,hair=labels(rgb);n=0;accepted=0
    for y in range(165,207):
        first=np.flatnonzero(~bg[y,:110]);lf=np.flatnonzero(skin[y,:110])
        if not len(first) or not len(lf):continue
        # The far cheek is visible to the left on this registered oblique.
        start=next((a for a,b in runs(skin[y,:140]) if b-a>=9),None)
        if start is None or start<=first[0]:continue
        n+=int(bg[y,first[0]:start].sum());accepted+=1
    if accepted<24:raise ValueError("No reliable far-cheek and hair support")
    return dict(rows=accepted,backgroundAreaPx=n)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('sheet',type=Path);p.add_argument('film',type=Path);p.add_argument('side_dir',type=Path);p.add_argument('registered_oblique',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    src=Image.open(a.sheet)
    def ref(left):return capture(src.crop((left,177,left+485,840)),321,False)
    panels={'author:90':profile(ref(535)),'author:26':holes(ref(1460))}
    for name,frame in [('positive',31),('negative',14)]:
        panels['film:'+name]=profile(capture(Image.open(a.film/f'{frame:03d}.png'),511,name=='negative'))
    for yaw in [90,-90]:
        panels['model:'+str(yaw)]=profile(capture(Image.open(a.side_dir/f'{yaw}.png'),391,yaw<0))
    panels['model:26']=holes(capture(Image.open(a.registered_oblique),391,False));v=json.dumps(panels,indent=2)
    if a.output:a.output.write_text(v+'\n')
    else:print(v)
