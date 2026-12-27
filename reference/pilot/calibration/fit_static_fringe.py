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
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('observations',type=Path);p.add_argument('profile',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    src=json.loads(a.observations.read_text());role=json.loads(a.profile.read_text())
    for leaf,offset in compile_offsets(src).items():role['hair']['leaves'][leaf-1]['restTipOffsetMm']=offset
    a.output.write_text(json.dumps(role,indent=2)+'\n')
