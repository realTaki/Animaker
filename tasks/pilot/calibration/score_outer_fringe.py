"""Score signed projected silhouette errors for Pilot's two outer fringe leaves.
Input images are private local assets. Uses the role's existing frozen stations
and one isotropic baseline crop per pose; never rematches or rescales a candidate.
Only rows showing *hair* on source and the actual selected ID on the baseline
are admissible. Report per-angle failures and equal-weight angles, not fit to
held angles or count scanlines as independent observations.
"""
from pathlib import Path
import json,argparse,sys
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from reference.pilot.calibration.measure_fringe import STATIONS,box
from base.fit.visible_handles import read_box

def setup(im,h,xf=None):
    xf=box(im,h) if xf is None else xf
    rgb=read_box(im,xf)
    return rgb,np.linalg.norm(rgb.astype(float)-rgb[:3].mean((0,1)),axis=2)>36,xf

def navy(p):
    r,g,b=map(float,p);return r<126 and g<128 and r+8<b<169

def edge(mask,y,s):
    visible=np.flatnonzero(mask[y])
    return int(visible[0] if s==1 else visible[-1]) if len(visible) else None

def score_one(src,baseline,ids,candidate,yaw):
    if yaw==0:return [] # Neither front extremum belongs to the two lateral leaves.
    ref,m0,_=setup(src,511);old,m1,reg=setup(baseline,391)
    _,m2,_=setup(candidate,391,reg);part=read_box(ids,reg)
    s=1 if yaw>0 else -1;leaf=1 if yaw>0 else 7;rows=[]
    for y in range(78,143):
        p,q,r=(edge(m,y,s) for m in (m0,m1,m2))
        if p is None or q is None:continue
        if not (0<=q+2*s<part.shape[1] and 0<=p+2*s<ref.shape[1]):continue
        rr,gg,_=part[y,q+2*s]
        if not navy(ref[y,p+s*2]) or not navy(old[y,q+s*2]) or abs(int(rr)-round(255*leaf/8))>2 or abs(int(gg)-51)>2:continue
        rows.append(dict(y=y,targetX=p,baselineX=q,candidateX=r))
    return rows

def summarize(observations,angles):
    """Frozen eligibility: never drop an angle because its candidate vanished."""
    pose={};eligible=[];missing=[];rows=[]
    for yaw in angles:
        v=observations[str(yaw)]
        skipped=sum(x['candidateX'] is None for x in v)
        ab=None
        if len(v)>=4:
            eligible.append(yaw)
            if skipped: missing.append(yaw)
            else:
                ab=[float(np.mean([abs(x[key]-x['targetX']) for x in v])) for key in ('baselineX','candidateX')]
                rows.append(ab)
        pose[str(yaw)]=dict(rows=v,missingCandidate=skipped,meanAbs=ab)
    return pose,dict(eligibleAngles=eligible,incompleteCandidateAngles=missing,
                     unobservedAngles=[y for y in angles if y not in eligible],
                     equalAngleMean=np.mean(rows,axis=0).tolist() if rows and not missing else None)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('sources','baseline','baseline_id','candidate','out'): p.add_argument(name,type=Path)
    a=p.parse_args();role=json.loads((Path(__file__).resolve().parents[1]/'profile/pilot-fringe-turntable.json').read_text())
    observations={}; data={}; splits={}
    for split in ('fitYaw','checkYaw'):
        for yaw in role[split]:
            fname=f'{yaw}.png'
            with Image.open(a.sources/f'{STATIONS[yaw]:03}.png') as src, Image.open(a.baseline/fname) as before, Image.open(a.baseline_id/fname) as ids, Image.open(a.candidate/fname) as after:
                observations[str(yaw)]=score_one(src,before,ids,after,yaw)
        per,groups=summarize(observations,role[split])
        data.update(per);splits[split]=groups
    a.out.write_text(json.dumps(dict(poses=data,split=splits),indent=2)+'\n')
    print(json.dumps(splits))
if __name__=='__main__':main()
