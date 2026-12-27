"""Trace the two visible upper edges of the same long temple lock in Pilot's original
sheet and fixed-camera, depth-tested hair-ID captures. Distances are horizontal
pixels on a uniform 412px-head plate. The two provisional author edge windows
are manual identity labels; measurements are neither 3D truth nor ear size.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from base.fit.visible_handles import registered_box
from .score_temporal_wrap import AUTHOR, register
from .score_crown_pigment import read_png
STATIONS=np.asarray([55,70,90,110,130,150,170,190,210,230,245])
WINDOWS={
 90:([150,164,174,182,189,194,200,204,207,208,209],[220,232,242,252,258,263,265,268,269,270,270]),
 26:([221,239,258,273,284,294,302,307,311,311,312],[293,310,324,335,344,351,356,360,361,362,362]),
 0:([279,296,313,325,336,346,352,357,359,361,362],[328,344,360,372,379,387,390,392,393,394,394])}

def authored(rgb,angle):
    if rgb.shape!=(502,492,3) or angle not in WINDOWS:
        raise ValueError('Expected the registered author plate and known camera')
    red,green,blue=rgb.astype(float).transpose(2,0,1)
    shade=gaussian_filter(.21*red+.72*green+.07*blue,1)
    grad=np.abs(np.gradient(shade,axis=1))
    out=[]
    for i,y in enumerate(STATIONS):
        pair=[]
        for edge in WINDOWS[angle]:
            center=edge[i]; x=np.arange(center-8,center+9)
            score=shade[y-2:y+3,x].mean(0)-.33*grad[y-2:y+3,x].mean(0)+.045*(x-center)**2
            pair.append(int(x[np.argmin(score)]))
        out.append(pair)
    return np.asarray(out)

def visible(mask):
    if mask.shape!=(502,492) or mask.dtype!=bool:
        raise ValueError('Expected registered binary visible-ID mask')
    rows=[];previous=None
    for y in STATIONS:
        xs=np.flatnonzero(mask[y])
        runs=[g for g in np.split(xs,np.flatnonzero(np.diff(xs)>2)+1) if len(g)>=10]
        if not runs:
            rows.append(None);continue
        # Select from visible runs only, without looking at the original.
        selected=max(runs,key=lambda g:len(g) if previous is None else len(g)-.30*abs(g.mean()-previous))
        previous=selected.mean();rows.append([int(selected[0]),int(selected[-1])])
    return rows

def measure(sheet,baseline,drawing_ids_before,drawing_ids_after):
    result={}
    with Image.open(sheet) as ref:
        if ref.size!=(2000,1125): raise ValueError('Expected complete original Pilot design sheet')
        for angle,left in AUTHOR.items():
            src=ref.crop((left,177,left+485,840))
            target=authored(register(src,322,src),angle);old=read_png(baseline,angle)
            size,xf=registered_box(old,382,412,(246,8),(492,502))
            x=np.arange(492); samples={}
            for tag,path in [('before',drawing_ids_before),('after',drawing_ids_after)]:
                ids=np.asarray(read_png(path,angle).transform(size,Image.Transform.AFFINE,xf,Image.Resampling.NEAREST),float)
                part=np.rint(ids[:,:,0]/25.5-.5).astype(int);u=ids[:,:,1]*4/255-2
                samples[tag]=visible((part==2)&(u<1.5)&(x>(70 if angle==90 else 245))&(x<(310 if angle==90 else 420)))
            # Denominator is the same even if a candidate unexpectedly obscures a row.
            use=(STATIONS>=70)&(STATIONS<=190)
            use&=np.asarray([a is not None and b is not None for a,b in zip(samples['before'],samples['after'])])
            def score(rows):
                measured=np.asarray([[np.nan,np.nan] if row is None else row for row in rows])
                e=measured[use]-target[use]
                return {'n':len(e),'MAEPx':np.abs(e).mean(0).round(2).tolist() if len(e) else None,
                        'signedMeanPx':e.mean(0).round(2).tolist() if len(e) else None,'rows':rows}
            result[angle]={k:score(v) for k,v in samples.items()}
            result[angle].update(authorEdges=target.tolist(),stations=STATIONS.tolist(),commonScoredRows=STATIONS[use].tolist())
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['sheet','baseline','drawing_ids_before','drawing_ids_after']: p.add_argument(k,type=Path)
    print(json.dumps(measure(**vars(p.parse_args())),indent=2))
