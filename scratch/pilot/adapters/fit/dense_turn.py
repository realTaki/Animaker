"""Sparse-in-time is not sparse-in-angle: select and audit constraints from
a reviewed *continuous pose track*. No frames are independently aligned.
Coordinates are object yaw in degrees; positive and negative turns read
different observations. A valid observation has one frame ID and camera pose.
"""
import math

def signed(yaw):
    return (float(yaw)+180.)%360.-180.

def distance(a,b):
    return abs(signed(a-b))

def select_views(samples,holdout,step=6.,buffer=3.,min_confidence=.50):
    """Each (centre, halfwidth) is one predeclared held-out ANGULAR sector.
    Confidence already includes cut/reversal checks upstream. Near neighbours
    on either temporal pass are withheld together, never one per video frame.
    """
    if not 1<=step<=45 or buffer<0 or not holdout: raise ValueError('Invalid angular protocol')
    n=max(1,round(360./step)); spacing=360./n
    uniq=set();bins={};excluded=[]
    for s in samples:
        f=int(s['frame']);y=signed(s['yaw']); conf=float(s['confidence'])
        if f in uniq:raise ValueError('Duplicate source frame ID')
        uniq.add(f)
        if not all(math.isfinite(v) for v in (y,conf)) or not 0<=conf<=1:raise ValueError('Bad numeric pose')
        ds=min(distance(y,c)-w for c,w in holdout)
        if not s.get('usable',True) or conf<min_confidence or 0<ds<=buffer:
            excluded.append(f);continue
        split='holdout' if ds<=0 else 'fit'
        b=int(math.floor(((y+spacing/2)%360.)/spacing+1.e-9))%n
        # Never let a dozen near-duplicates outweigh an under-sampled angle.
        key=(split,b);score=conf-.10*distance(y,b*spacing)/spacing
        if key not in bins or score>bins[key][0]:
            if key in bins:excluded.append(bins[key][1]['frame'])
            bins[key]=(score,{**s,'frame':f,'yaw':y,'confidence':conf,'split':split,'bin':b})
        else:excluded.append(f)
    rows=sorted((r for _,r in bins.values()),key=lambda r:r['yaw'])
    if not any(r['split']=='fit' for r in rows) or not any(r['split']=='holdout' for r in rows):
        raise ValueError('Fit and withheld directions must both be represented')
    angles=sorted((r['yaw']%360) for r in rows)
    gaps=[(angles[(i+1)%len(angles)]-a)%360. for i,a in enumerate(angles)]
    return rows,dict(stepDegrees=spacing,holdoutSectors=holdout,guardDegrees=buffer,
                     used=len(rows),excludedFrames=sorted(excluded),maxGapDeg=round(max(gaps),3))

def balance_observations(rows):
    """Normalize within each camera, then restore its one confidence weight;
    a camera with more unobstructed contour rows cannot dominate the fit."""
    totals={}
    for r in rows:totals[r['frame']]=totals.get(r['frame'],0.)+r['weight']
    nominal=sum(totals.values())/max(1,len(totals))
    return [{**r,'weight':r['weight']*nominal/totals[r['frame']]*r.get('confidence',1.)} for r in rows]

def summary(values,rows):
    import numpy as np
    by={}
    for r,v in zip(rows,values):by.setdefault((r['split'],r['frame'],r['yaw']),[]).append(abs(float(v)))
    return {s:{'viewCount':len(q),'angleBalancedMaeMm':round(float(np.mean(q)),3),
               'p90ViewMaeMm':round(float(np.quantile(q,.90)),3),'worstViewMaeMm':round(max(q),3)}
            for s in ('fit','holdout') if (q:=[np.mean(v) for (k,_,_),v in by.items() if k==s])}
