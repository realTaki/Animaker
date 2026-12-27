"""One shared scale per source sheet / physical camera, measured in a front rest frame.

The printed and rendered Pilot have a dark chin contour against the neck.
Search the median warm-skin-to-ink transition inside the approximate chin
window in plain RGB. Output includes the actual observed rows used. Apply
these two fixed scales to all later angles; recalibrating every variant
would incorrectly remove a real change in its crown or jaw shape.
"""
from __future__ import annotations
import argparse,json
import numpy as np
from PIL import Image
from base.fit.visible_handles import registered_box

def front_scale(im, rough_height):
    a=np.asarray(im.convert('RGB'),dtype=float)
    # registered_box only locates the crown and gives a rough horizontal
    # midpoint. Its guessed height never enters the final axis scale.
    _,m=registered_box(im,rough_height,rough_height,(0,0),im.size)
    x=int(round(m[2]));top=int(round(m[5]));h,w=a.shape[:2]
    if not 2<=x<w-2:raise ValueError('Missing front midline')
    col=np.median(a[:,x-2:x+3],axis=1)
    lo=max(4,top+int(.90*rough_height));hi=min(h-5,top+int(1.07*rough_height))
    for y in range(lo,hi):
        before=np.median(col[y-4:y],axis=0)
        if not (before[0]>224 and before[1]>180 and before[0]-before[2]>12):continue
        if not (before[0]-col[y,0]>44 and before[0]-col[y+1,0]>44):continue
        edge=np.where(col[y:y+4,0]<before[0]-48)[0]
        if edge.size and col[y+min(3,int(edge[-1])+1),0]>115:
            # Median of the two leading ink samples suppresses the deeper
            # warm neck tone and does not accidentally measure to the collar.
            cy=y+.5
            return dict(topY=top,chinEdgeY=cy,inkRows=[int(y),int(y+1)],
                        midX=x,headHeightPx=float(cy-top),roundedHeightPx=int(np.floor(cy-top+.5)))
    raise ValueError('Visible warm face-to-ink chin transition not found')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('author_sheet');ap.add_argument('baseline_front')
    args=ap.parse_args()
    with Image.open(args.author_sheet) as s,Image.open(args.baseline_front) as b:
        if s.size!=(2000,1125) or b.size!=(480,520):raise ValueError('Expected documented source sheet and frozen camera resolution')
        print(json.dumps({'source':front_scale(s.crop((45,177,530,840)),322),'baseline':front_scale(b,391)},indent=2))
