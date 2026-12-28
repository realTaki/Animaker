"""Compare crown clearance in source film, baseline and candidate actual renders.

Use the same fixed camera, pixel canvas and lighting when generating baseline
and candidate. Only baseline is used to find the model eye; if a separate
change moved that eye this comparison is invalid. Source pose assignments and
approximate near-iris windows are observations, not synthesized ground truth.
"""
from pathlib import Path
import argparse,json
import numpy as np
from scipy import ndimage as nd
from PIL import Image
from reference.pilot.calibration.score_outer_fringe import setup

# yaw, source frame (local four-fps frames), source and model near-iris search
# window centers in the already established 201-pixel frontal-head ruler.
STATIONS=[(0,1,144,135,144,140),(-34,8,124,135,122,141),(32,36,107,134,104,139),
          (44,35,94,133,90,141),(-60,11,155,135,152,140),(90,31,53,134,57,140)]

def eye_y(im, h, x, y, transform=None):
    if transform is None: _,_,transform=setup(im,h)
    a=np.asarray(im.convert("RGB"),dtype=float);r,g,b=a.transpose(2,0,1)
    Y,X=np.indices(a.shape[:2]);c=transform[1];cx=c[0]*x+c[2];cy=c[4]*y+c[5]
    m=(abs(X-cx)<h*.052)&(abs(Y-cy)<h*.051)&(b>g+11)&(b>r+17)&(g>r+5)&(g>48)
    labels,n=nd.label(m);candidates=[]
    for j in range(1,n+1):
        count=int((labels==j).sum())
        if count<4:continue
        iy,ix=nd.center_of_mass(m,labels,j)
        quality=count/(1+((ix-cx)**2+(iy-cy)**2)/(h*.023)**2)
        candidates.append((quality,iy))
    if not candidates:raise ValueError("No measured near iris in the calibrated window")
    return max(candidates)[1]

def crown(im):
    a=np.asarray(im.convert("RGB"),dtype=float);fg=np.linalg.norm(a-a[:3].mean((0,1)),axis=-1)>32
    rows=np.flatnonzero(fg[:,im.width//4:3*im.width//4].sum(1)>3)
    if not len(rows):raise ValueError("No crown against the expected plain background")
    return int(rows[0])

def score(source,baseline,candidate):
    out={};errors=[]
    for yaw,frame,sx,sy,mx,my in STATIONS:
        src=Image.open(source/f"{frame:03d}.png");old=Image.open(baseline/f"{yaw}.png");new=Image.open(candidate/f"{yaw}.png")
        if old.size!=new.size: raise ValueError("Baseline/candidate capture canvas changed")
        _,_,reg=setup(old,391)
        eye=eye_y(old,391,mx,my,reg); measured=eye_y(new,391,mx,my,reg)
        if abs(eye-measured)>.5:raise ValueError(f"Eye moved at yaw {yaw}; compare eye pose separately")
        values=np.array([(eye_y(src,511,sx,sy)-crown(src))*201/511,
                         (eye-crown(old))*201/391,(eye-crown(new))*201/391])
        e=abs(values[1:]-values[0]);errors.append(e)
        out[str(yaw)]={"crown_to_near_iris_per201":values.round(2).tolist(),"absolute_error":e.round(2).tolist()}
    return {"poses":out,"mean_absolute_error":np.mean(errors,axis=0).round(2).tolist()}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ["source","baseline","candidate"]:p.add_argument(name,type=Path)
    args=p.parse_args();print(json.dumps(score(args.source,args.baseline,args.candidate),indent=2))
