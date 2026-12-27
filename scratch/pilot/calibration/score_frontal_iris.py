"""Read Pilot's frontal pigment spacing from three known source layouts.

Uses the original colored front design, the generated reference turn and
fixed-frame model captures. This is an appearance landmark, not the physical
3D eyeball center. Each source must match its expected full image dimensions.
Returns pixels and inter-iris spacing divided by that source's head height.
Raw source images and results stay outside Git.
"""
from pathlib import Path
import argparse,json
import numpy as np
from PIL import Image
from scipy import ndimage as nd
LAYOUTS={
 'turnaround':((2000,1125),322,[(205,444,259,482),(314,444,363,482)]),
 'film':((720,1280),511,[(240,466,312,523),(411,466,479,523)]),
 'fixed':((480,520),391,[(157,268,207,319),(273,268,323,319)])}

def spacing(pic,layout):
    size,head,windows=LAYOUTS[layout]
    if pic.size!=size:raise ValueError(f'{layout} requires {size}, got {pic.size}')
    eyes=[]
    for x0,y0,x1,y1 in windows:
        a=np.asarray(pic.convert('RGB').crop((x0,y0,x1,y1)),dtype=float)
        r,g,b=a.transpose(2,0,1);mask=(b>r+20)&(b>g+9)&(g>.90*r)&(g>46)
        lab,n=nd.label(mask)
        if not n:raise ValueError('No colored iris in frozen window')
        counts=np.bincount(lab.ravel());counts[0]=0;i=int(np.argmax(counts));yy,xx=np.where(lab==i)
        if len(xx)<60 or len(xx)>.7*mask.size or xx.min()==0 or yy.min()==0 or xx.max()==mask.shape[1]-1 or yy.max()==mask.shape[0]-1:raise ValueError('Unusable or clipped iris in frozen window')
        eyes.append(dict(center=[float(x0+xx.mean()),float(y0+yy.mean())],width=int(np.ptp(xx))+1,height=int(np.ptp(yy))+1))
    return {'headHeight':head,'eyes':eyes,'spacingH':(eyes[1]['center'][0]-eyes[0]['center'][0])/head}
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('design',type=Path);p.add_argument('film_front',type=Path);p.add_argument('fixed_front',nargs='+',type=Path);a=p.parse_args()
    for name,kind in [(a.design,'turnaround'),(a.film_front,'film')]+[(f,'fixed') for f in a.fixed_front]:
        with Image.open(name) as im: print(json.dumps({'file':str(name),**spacing(im,kind)}))
