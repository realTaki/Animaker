"""Recheck Pilot's static crown pigment with the authored sheet and actual visible ribbons.

Requires source turnaround (external), original fixed-camera frames, a candidate's
frames, and the baseline hair drawing-coordinate ID diagnostic (hairIDs=1).
Register baseline once per view; no deforming images and no borrowing unseen pixels.
A registered source has no true atlas correspondence: these boxes are location and
value checks, not recovered UV texture samples or camera ground truth.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from base.fit.visible_handles import registered_box
from .score_temporal_wrap import AUTHOR, register


def sample(art, before, after, ids):
    if art.shape != (502,492,3) or any(a.shape != art.shape for a in (before,after,ids)):
        raise ValueError('Expected RGB data on the common 492 x 502 plate')
    r,g,b = art.astype(float).transpose(2,0,1)
    y,x = np.ogrid[:502,:492]
    # Restricted to navy colour in the reference. Do not use eyes or skin to
    # fit values, or assume a hidden strip is a dark measurement.
    observable = (y>45)&(y<195)&(x>55)&(x<438)&(b>r+9)&(b>g+6)&(r<145)&(b<178)
    code,u,v = ids.astype(float).transpose(2,0,1)
    ribbon = np.rint(code/25.5-.5).astype(int)
    u,v = u*4/255-2, 1450+250*v/255
    output={}
    for name,region in [('outerTemple',(ribbon==0)&(u>=1.4)&(u<1.72)),
                        ('longFrontLock',(ribbon==2)&(abs(u)<.7))]:
        m = observable & region & (v>1590)&(v<1660)
        if m.sum()<25:
            output[name]=None
            continue
        row={'area':int(m.sum())}
        for tag,img,blue,green in [('drawing',art,107,74),('baseline',before,113,72),
                                    ('candidate',after,113,72)]:
            _,ig,ib=img.astype(float).transpose(2,0,1)
            light=m&(ib>blue)&(ig>green)
            row[tag]={'brightFraction':round(float(light.sum()/m.sum()),4),
                      'markHeightMmQ15_50_85':np.round(np.quantile(v[light],[.15,.50,.85]),1).tolist() if light.sum()>=7 else None}
        output[name]=row
    return output


def read_png(root,a):
    with Image.open(root/f'dressed-{a}.png') as im:
        if im.size!=(480,520):
            raise ValueError('Expected original fixed-camera 480 x 520 frames')
        return im.convert('RGB')


def measure(sheet, baseline_dir, candidate_dir, hair_id_dir):
    out={}
    with Image.open(sheet) as ref:
        if ref.size!=(2000,1125):
            raise ValueError('Expected complete original 2000 x 1125 author sheet')
        for a,left in AUTHOR.items():
            drawing=ref.crop((left,177,left+485,840)).convert('RGB')
            old,new,ids=(read_png(path,a) for path in (baseline_dir,candidate_dir,hair_id_dir))
            size,xf=registered_box(old,382,412,(246,8),(492,502))
            id_frame=ids.transform(size,Image.Transform.AFFINE,xf,Image.Resampling.NEAREST)
            out[a]=sample(register(drawing,322,drawing),register(old,382,old),
                          register(new,382,old),np.asarray(id_frame))
    return out


if __name__=='__main__':
    q=argparse.ArgumentParser(description=__doc__)
    for key in ('sheet','baseline_dir','candidate_dir','hair_id_dir'):
        q.add_argument(key,type=Path)
    print(json.dumps(measure(**vars(q.parse_args())),indent=2))
