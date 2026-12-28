"""Trace visible central lip ink on the author and an actual frozen camera.

Semantics: the source front/oblique show two concentrations inside the same
contact curve.  A gap in this pigment is not a second mouth.
Do not compare front and profile as if their crowns defined an exact pose.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as nd

from base.fit.visible_handles import registered_box
from .score_temporal_wrap import register

AUTHOR = {0:(45,(286.3,537.5)),26:(1460,(1681.7,536.4)),90:(535,(646.,531.))}


def components(rgb, limit=166):
    r,g,b=rgb.astype(float).transpose(2,0,1)
    labels,_=nd.label((.25*r+.60*g+.15*b)<limit)
    group=[]
    for i,ss in enumerate(nd.find_objects(labels),1):
        if ss is None:continue
        y,x=ss; yy,xx=np.where(labels[ss]==i)
        if len(xx)<2:continue
        group.append({'box':[x.start,y.start,x.stop,y.stop],
                      'pixels':len(xx),'centroid':[float(x.start+xx.mean()),float(y.start+yy.mean())]})
    return group


def collect(source, frozen, candidate):
    art=Image.open(source); out={}
    for yaw,(left,point) in AUTHOR.items():
        orig=art.crop((left,177,left+485,840))
        before=Image.open(frozen/f'dressed-{yaw}.png')
        after=Image.open(candidate/f'dressed-{yaw}.png')
        _,af=registered_box(orig,322,412,(246,8),(492,502))
        cx=round((point[0]-left-af[2])/af[0]);cy=round((point[1]-177-af[5])/af[4])
        out[yaw]={}
        for key,image,head,base in [('author',orig,322,orig),('before',before,382,before),('after',after,382,before)]:
            roi=register(image,head,base)[cy-13:cy+16,cx-30:cx+31]
            out[yaw][key]=components(roi)
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['source','baseline','candidate']:p.add_argument(key,type=Path)
    args=p.parse_args();print(json.dumps(collect(args.source,args.baseline,args.candidate),indent=1))
