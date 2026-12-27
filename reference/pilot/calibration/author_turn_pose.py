"""Estimate the pose of the authored oblique drawing, independently of the mesh.

The source panel ordinates are pixel measurements on Pilot's 2000x1125 bust
turnaround. Front gives X/Y, profile gives sagittal depth relative to iris
meridian. A single orthographic rigid rotation and XY translation predicts all
oblique landmarks; no scale refit, per-feature warp, or image pixels in the
repository. A 2D illustration is not guaranteed to represent an exact camera.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import least_squares

# x,y in the original sheet. Iris centers are segmented pigment, not ball
# centers; the tip mark, mouth seam and underside of the chin are traced.
FRONT=((234.3,463.3),(337.6,462.6),(286.6,506.),(286.3,537.5),(286.,579.))
PROFILE_X=(670.5,670.5,616.5,646.,663.)
OBLIQUE=((1637.4,466.9),(1731.8,458.1),(1661.5,505.5),(1681.7,536.4),(1687.2,578.8))
LABELS=('far iris','near iris','nose tip mark','mouth seam','chin')
def measure(keys=tuple(range(5))):
    points=np.column_stack((np.asarray(FRONT)-[286.,463.],670.5-np.asarray(PROFILE_X)))
    source=np.asarray(OBLIQUE);keep=list(keys)
    if len(set(keep))<4 or min(keep)<0 or max(keep)>=5: raise ValueError('Need >=4 different authored anchors')
    def project(params):
        a,b,r=np.deg2rad(params[:3]);c=np.cos;s=np.sin;x,y,z=points.T
        h=c(a)*x-s(a)*z;v=c(b)*y+s(b)*(s(a)*x+c(a)*z)
        return np.column_stack((h*c(r)-v*s(r)+params[3],v*c(r)+h*s(r)+params[4]))
    fit=least_squares(lambda q:(project(q)-source)[keep].ravel(),[25,-2,-3,1684,463],
        loss='soft_l1',f_scale=1,bounds=([5,-20,-15,1600,430],[50,20,15,1760,500]))
    if not fit.success:raise ValueError('Pose did not converge')
    return {'yawPitchRollDeg':fit.x[:3].tolist(),'translationPx':fit.x[3:].tolist(),
        'residualPixels':dict(zip(LABELS,(project(fit.x)-source).tolist()))}
if __name__=='__main__':
    import json
    print(json.dumps({'all':measure(),'noNose':measure((0,1,3,4)),'noMouth':measure((0,1,2,4))},indent=2))
