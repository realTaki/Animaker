"""Build private reference/model comparison plates from the fixed temporal-wrap protocol.

No pose is estimated; source and both real rendered runs share the registration
in score_temporal_wrap. The optional line plate represents only observed
skin-to-hair boundaries and isolated visible aperture, not an invisible ear.
"""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
import numpy as np
from scipy import ndimage as nd

from .score_temporal_wrap import AUTHOR, ear_island, register, skin_extent

def _mask(rgb,yaw):
    mask = np.zeros(rgb.shape[:2],bool)
    for y,(x0,x1) in skin_extent(rgb,yaw).items():
        mask[y,x0]=mask[y,x1-1]=True
    if yaw in (0,26):
        obs = ear_island(rgb,yaw)
        if obs:
            x,y,x2,y2=obs['bbox']; region=rgb[y:y2,x:x2];r,g,b=region.transpose(2,0,1)
            warm=(r>135)&(r>g+7)&(r>b+15)
            label,_=nd.label(warm); obj=label==np.argmax(np.bincount(label.ravel())[1:])+1
            mask[y:y2,x:x2]|=obj & ~nd.binary_erosion(obj)
    return nd.binary_dilation(mask)

def make(sheet,before,after,outdir):
    w,h=285,290
    panel=Image.new('RGB',(w*3,2*h+52),'#243340')
    overlay=Image.new('RGB',(w*3,h+68),'#243340')
    font=ImageFont.load_default(size=15); small=ImageFont.load_default(size=13)
    def add(dest,tile,x,y):
        dest.paste(tile.crop((8,12,484,494)).resize((w,h),Image.Resampling.LANCZOS),(x,y))
    with Image.open(sheet) as orig:
        if orig.size!=(2000,1125):
            raise ValueError('Expected original turnaround')
        for col,(yaw,left) in enumerate(AUTHOR.items()):
            source=orig.crop((left,177,left+485,840)).convert('RGB')
            with Image.open(before/f'dressed-{yaw}.png') as base, Image.open(after/f'dressed-{yaw}.png') as model:
                if base.size!=model.size or base.size!=(480,520):
                    raise ValueError('Expected both 480x520 renders')
                a=register(source,322,source); b=register(model,382,base)
            A,B=Image.fromarray(a.astype('uint8')),Image.fromarray(b.astype('uint8'))
            add(panel,A,col*w,25);add(panel,B,col*w,h+51)
            m1,m2=_mask(a,yaw),_mask(b,yaw)
            rgb=np.asarray(B,dtype=float)*.36+65
            for m,c in ((m1,(42,232,246)),(m2,(255,102,79)),(m1&m2,(255,241,171))):
                rgb[m]=c
            add(overlay,Image.fromarray(rgb.astype('uint8')),col*w,25)
            for dest in [panel,overlay]:
                ImageDraw.Draw(dest).text((w*col+6,2),f'{yaw} deg'+('  |  source pose fitted' if yaw==26 else ''),font=small,fill='white')
    pen=ImageDraw.Draw(panel);pen.text((7,h+29),'ACTUAL 3D RENDER  |  same camera, matched head height',font=font,fill='white')
    ImageDraw.Draw(overlay).text((6,h+31),'Cyan: source    Coral: visible model edges    Cream: overlap',font=font,fill='white')
    outdir.mkdir(parents=True,exist_ok=True)
    panel.save(outdir/'reference-vs-actual.jpg',quality=95)
    overlay.save(outdir/'visible-edge-overlay.jpg',quality=96)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['source','before','after','outdir']:p.add_argument(k,type=Path)
    a=p.parse_args();make(a.source,a.before,a.after,a.outdir)
