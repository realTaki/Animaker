"""Pilot's fixed-camera test of a wrap around the cheek, rather than a lateral translation.

Inputs are an authored 2000×1125 turnaround and two 480×520 PNG directories
(dressed-{0,26,90,-90}.png). Images stay external. Profile coordinates are
nose-relative on a 206px head. Face-window rows and ear areas are crown-relative
on a 412px head; the *same* baseline transform is used for both model variants.
These measure visible colour boundaries, not a hidden jaw or complete ear.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as nd

from base.fit.visible_handles import registered_box
from .score_temporal_placement import compare_lock_curves, quantify, runs

AUTHOR = {0:45, 26:1460, 90:535}
EAR = {0:(335,218,416,330), 26:(335,218,418,330)}


def register(image, head, baseline):
    size, affine = registered_box(baseline, head, 412, (246,8), (492,502))
    bg = tuple(np.median(np.asarray(image.convert('RGB'))[:3], axis=(0,1)).astype(int))
    return np.asarray(image.convert('RGB').transform(size, Image.Transform.AFFINE, affine,
                      Image.Resampling.BICUBIC, fillcolor=bg), dtype=int)


def skin_extent(rgb, yaw):
    r,g,b = rgb.transpose(2,0,1)
    skin = (r>224)&(g>182)&(b>164)&(r>g+7)
    center = {0:246,26:210,90:155}[yaw]
    return {y: np.array([x,z]) for y in range(300,391)
            for x,z in runs(nd.binary_closing(skin[y],iterations=2))
            if x < center < z and z-x > 55}


def ear_island(rgb, yaw):
    """One isolated warm pinna aperture; merged skin is unobservable, not zero."""
    x0,y0,x1,y1 = EAR[yaw]
    r,g,b = rgb.transpose(2,0,1)
    lab,_ = nd.label((r>135)&(r>g+7)&(r>b+15))
    valid = []
    for i,slices in enumerate(nd.find_objects(lab),1):
        if slices is None:
            continue
        yy,xx = slices
        if x0<=xx.start<=x1 and y0<=yy.start<=y1:
            area = int((lab[slices]==i).sum())
            if 70 < area < 8000:
                valid.append(dict(areaPx2=area,bbox=[xx.start,yy.start,xx.stop,yy.stop]))
    return valid[0] if len(valid)==1 else None


def measure(sheet, before, after, author_head=322., model_head=382.):
    with Image.open(sheet) as im:
        if im.size != (2000,1125):
            raise ValueError('Expected uncropped author turnaround')
        author = {a:im.crop((x,177,x+485,840)).convert('RGB') for a,x in AUTHOR.items()}
    out = dict(scale=dict(sourceHeadPx=author_head,modelHeadPx=model_head,
                          windowPx=412,profilePx=206),views={})
    for a in [0,26,90,-90]:
        with Image.open(before/f'dressed-{a}.png') as i, Image.open(after/f'dressed-{a}.png') as j:
            if i.size != (480,520) or j.size != i.size:
                raise ValueError('Expected both original fixed cameras at 480×520')
            baseline,model = i.convert('RGB'),j.convert('RGB')
        src=author[abs(a)]; result={}
        if a>=0:
            imgs=[register(src,author_head,src), register(baseline,model_head,baseline),
                  register(model,model_head,baseline)]
            rows=[skin_extent(img,a) for img in imgs]
            common=sorted(rows[0].keys() & rows[1].keys() & rows[2].keys())
            if len(common)<20:
                raise ValueError(f'Insufficient common cheek rows at {a}°')
            result['commonRows']=len(common)
            for tag,row,img in zip(['author','before','after'],rows,imgs):
                delta=np.array([row[y]-rows[0][y] for y in common])
                result[tag]={'visibleSkinLeftRightMAEPx':np.abs(delta).mean(0).tolist()}
                if a in EAR:
                    result[tag]['isolatedVisibleEar']=ear_island(img,a)
        if abs(a)==90:
            ref=quantify(src,author_head)
            for tag,img in [('before',baseline),('after',model)]:
                frame=quantify(img,model_head,a<0)
                result.setdefault(tag,{})['noseRelativeLock']=compare_lock_curves(
                    ref['visibleLockRows'],frame['visibleLockRows'])
        out['views'][str(a)]=result
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['author_sheet','before_dir','after_dir']:
        p.add_argument(key,type=Path)
    p.add_argument('--author-head',type=float,default=322.)
    p.add_argument('--model-head',type=float,default=382.)
    a=p.parse_args()
    print(json.dumps(measure(a.author_sheet,a.before_dir,a.after_dir,a.author_head,a.model_head),indent=2))
