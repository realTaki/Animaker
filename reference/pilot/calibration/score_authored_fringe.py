"""Check visible outlines below the seven actual Pilot fringe leaves in the authored drawings.

Use same-pose screenshots and a depth-tested *baseline* hair-ID pass, produced
with pilotStudy.hairIDs(3). This measures what the artist leaves exposed, not
the identity or topology of a hidden drawn lock. No individual frame fitting.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as nd

from base.fit.visible_handles import read_box,registered_box
from .score_temporal_wrap import AUTHOR,register


def first_skin(rgb,lo=110,hi=277):
    if rgb.ndim!=3 or rgb.shape[-1]!=3 or not 0<=lo<hi<=len(rgb):
        raise ValueError('Expected registered RGB and a valid forehead band')
    r,g,b=np.asarray(rgb,dtype=int).transpose(2,0,1)
    mask=nd.binary_closing((r>145)&(r>g+5)&(r>b+9),iterations=2)[lo:hi]
    rows=np.full(mask.shape[1],np.nan)
    present=mask.any(0)
    rows[present]=lo+mask[:,present].argmax(0)
    return rows


def score(author,baseline,candidate,ids):
    if any(im.shape!=author.shape for im in [baseline,candidate,ids]):
        raise ValueError('Source, renders and semantic pass must be registered on the same canvas')
    s,b,c=map(first_skin,(author,baseline,candidate));r,g,_=np.asarray(ids,dtype=int).transpose(2,0,1)
    cols=np.where(np.isfinite(b)&np.isfinite(s)&np.isfinite(c))[0]
    y=b[cols].astype(int)-4
    result={}
    for leaf in range(1,8):
        # Real, baseline-visible solid face; not the stylised line or antialiasing.
        x=cols[(abs(g[y,cols]-51)<=4)&(abs(r[y,cols]-round(255*leaf/8))<=4)]
        if len(x)<8:
            continue
        old=b[x]-s[x]; new=c[x]-s[x]
        result[leaf]={'columns':len(x),'rangePx':[int(x.min()),int(x.max())],
                      'beforeMAEPx':float(abs(old).mean()),'afterMAEPx':float(abs(new).mean()),
                      'beforeMedianSignedPx':float(np.median(old)),'afterMedianSignedPx':float(np.median(new))}
    return result


def run(sheet,before,parts,after):
    out={}
    with Image.open(sheet) as src:
        if src.size!=(2000,1125):
            raise ValueError('Expected the original author sheet')
        for a,left in AUTHOR.items():
            source=src.crop((left,177,left+485,840)).convert('RGB')
            name=f'dressed-{a}.png'
            with Image.open(before/name) as b,Image.open(after/name) as c,Image.open(parts/name) as i:
                if any(x.size!=(480,520) for x in (b,c,i)):
                    raise ValueError('Expected fixed 480×520 cameras and matching semantic pass')
                transform=registered_box(b,382,412,(246,8),(492,502))
                out[a]=score(register(source,322,source),register(b,382,b),register(c,382,b),read_box(i,transform))
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['sheet','before','hair_ids','after']:p.add_argument(n,type=Path)
    args=p.parse_args()
    print(json.dumps(run(args.sheet,args.before,args.hair_ids,args.after),indent=2))
