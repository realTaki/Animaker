"""Compile registered, visible tip observations into a single three-dimensional
rest correction per hair leaf. Positive/negative views share every handle.
The held camera stations never enter optimization; use real renders to test them.
"""
from pathlib import Path
import argparse,json,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from base.fit.rest_handles import fit_handle

def compile_offsets(c):
    k=c['heightPixels']/c['referenceHeightMm']
    offsets={}
    for leaf in c['leafIds']:
        views=[]
        for yaw in c['fitYaw']:
            theta=np.deg2rad(yaw);J=k*np.array([[np.cos(theta),0,-np.sin(theta)],[0,-1,0]])
            for m in c['observations'][str(yaw)]:
                if m['leafId']==leaf:views.append(dict(jacobian=J,delta=np.subtract(m['referencePx'],m['modelPx']),confidence=m['confidence']))
        if len(views)>=3:
            x=fit_handle(views,ridge=c['ridge'],max_displacement=c['maxAxisMm'],pixel_transition=c['robustPixels'])
            offsets[leaf]=x.round(3).tolist()
    return offsets
def offsets_at_capture(profile, leaves):
    return {str(i): profile['hair']['leaves'][i-1].get('restTipOffsetMm', [0.,0.,0.]) for i in leaves}

def apply_offsets(record, profile):
    """Solve residuals against the *measured* baseline, never the destination.
    The original Pilot capture predates all tip corrections, hence its zero rest.
    Reapplying an identical measurement is idempotent, even to a fitted role.
    """
    from copy import deepcopy
    out=deepcopy(profile)
    baselines=record.get('baselineOffsetsMm')
    for leaf,residual in compile_offsets(record).items():
        rest=np.asarray(baselines[str(leaf)] if baselines is not None else [0.,0.,0.], dtype=float)
        if rest.shape!=(3,) or not np.isfinite(rest).all():raise ValueError('Invalid captured rest offset')
        out['hair']['leaves'][leaf-1]['restTipOffsetMm']=(rest+residual).round(3).tolist()
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('observations',type=Path);p.add_argument('profile',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    src=json.loads(a.observations.read_text());role=json.loads(a.profile.read_text())
    a.output.write_text(json.dumps(apply_offsets(src,role),indent=2)+'\n')
