"""Track the lower cheek silhouette, not a projected 'face size'.

Original external Pilot turnaround, actual neutral RGB baseline and candidate
directories (fixed dressed-{0,26,90}.png). One crown registration per view
is reused. Side metrics subtract each image's visible nose-tip x. Do not
use a neck-back colour boundary as an authored posterior jaw contour.
"""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image
from .score_temporal_wrap import AUTHOR,register
from .score_crown_pigment import read_png

def boundary(rgb,yaw):
    if yaw not in AUTHOR or rgb.shape!=(502,492,3):
        raise ValueError('Expected known whole-head registration')
    r,g,b=rgb.astype(int).transpose(2,0,1)
    skin=(r>190)&(g>148)&(b>127)&(r>g+8)&(r>b+12)
    lo,hi={0:(65,425),26:(45,374),90:(5,305)}[yaw]
    def spans(y):
        x=np.flatnonzero(skin[y])
        return [run for run in np.split(x,np.flatnonzero(np.diff(x)>2)+1) if len(run)>=7 and lo<run[0] and run[-1]<hi]
    nose=None
    if yaw==90:
        tips=[int(s[0]) for y in range(302,336) for s in spans(y) if s[0]<156]
        if not tips:raise ValueError('No visible nose to register the profile')
        nose=min(tips)
    ys=np.arange(357 if yaw==0 else 340,405,2);rows=[]
    for y in ys:
        seg=spans(y)
        if yaw==0:
            seg=[s for s in seg if s[-1]>=145 and s[0]<=345]
            rows.append([int(min(s[0] for s in seg)),int(max(s[-1] for s in seg))] if seg else None)
        else:
            seg=[s for s in seg if s[0]<(245 if yaw==26 else 170)]
            rows.append([int(min(s[0] for s in seg))-(nose or 0)] if seg else None)
    return ys,rows,nose

def measure(sheet,before,after):
    result={}
    with Image.open(sheet) as original:
        if original.size!=(2000,1125):raise ValueError('Expected complete design sheet')
        for a,left in AUTHOR.items():
            src=original.crop((left,177,left+485,840));old=read_png(before,a);new=read_png(after,a)
            obs=[boundary(register(x,h,base),a) for x,h,base in [(src,322,src),(old,382,old),(new,382,old)]]
            valid=[i for i in range(len(obs[0][0])) if all(m[1][i] is not None for m in obs)]
            if len(valid)<12:raise ValueError('Too few common below-cheekbone observations')
            curves=[np.asarray([v[1][i] for i in valid]) for v in obs]
            result[a]={'commonRows':obs[0][0][valid].tolist(),'curves':[s.tolist() for s in curves],
                       'noseX':[x[2] for x in obs],'beforeMAE':abs(curves[1]-curves[0]).mean(0).round(4).tolist(),
                       'afterMAE':abs(curves[2]-curves[0]).mean(0).round(4).tolist()}
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['sheet','before','after']:p.add_argument(k,type=Path)
    print(json.dumps(measure(**vars(p.parse_args())),indent=2))
