"""Fixed camera-gauge sparse or dense 2D section observations from ordinary RGB mask.
No target mesh, semantic component mask, skin weight or hidden ray use.
"""
import numpy as np
from body_model import camera,SIZE
# Semantic station selection based on the *neutral* ordinary source image.
# Below the arms: ankle/foot, calf, knee, thigh, hips, waist, chest; exposed neck.
HEIGHTS=[.07,.115,.20,.30,.43,.55,.70,.82,.925,.96,1.12]
ARM_X=[.22,.30,.39,.47]
C=camera(0)
def ypx(y):return int(round(C(np.array([[0.,y,0.]]))[0,1]))
def xpx(x):return int(round(C(np.array([[x,0.,0.]]))[0,0]))
SPARSE_ROWS=sorted(set(ypx(y)for y in HEIGHTS));SPARSE_COLS=sorted(set(xpx(x)for x in ARM_X))
DENSE_ROWS=sorted(set(SPARSE_ROWS)|set(range(ypx(.96),ypx(.07)+1,4))|set(range(ypx(1.13),ypx(1.09)+1,4)))
DENSE_COLS=sorted(set(SPARSE_COLS)|set(range(xpx(.19),xpx(.51)+1,4)))
def stations(arm):
    return {'front':SPARSE_ROWS if arm=='B' else DENSE_ROWS,'profile':SPARSE_ROWS if arm=='B' else DENSE_ROWS,'arm':SPARSE_COLS if arm=='B' else DENSE_COLS}
def band_endpoints(m,s,mode):
    val=[]
    for z in range(s-1,s+2):
        if mode=='arm':
            a=np.flatnonzero(m[:,z])
        elif mode=='front':
            # Source-native bilateral region functions; use positive-side actual silhouette.
            a=np.flatnonzero(m[z,SIZE[1]//2:])+SIZE[1]//2
        else:
            a=np.flatnonzero(m[z])
        if len(a):val.append([float(a[0]),float(a[-1])])
    if len(val)<3:return None
    return np.median(val,axis=0).tolist()
def measured(front,profile,arm='A'):
    return {mode:{str(s):band_endpoints(front if mode!='profile' else profile,s,mode)for s in rows}for mode,rows in stations(arm).items()}

def fixed_keys(obs,neutral,arm):
    """Freeze rows qualified by both ordinary source and known neutral.
    Sparse rows not qualified cause case refusal rather than changing its roster.
    Dense arm may omit unavailable rows, never candidate-dependent.
    """
    out={}
    for mode,rows in stations(arm).items():
        rr=[s for s in rows if obs[mode][str(s)]is not None and neutral[mode][str(s)]is not None]
        if arm=='B' and len(rr)!=len(rows):return None
        if not rr:return None
        out[mode]=rr
    return out

def residual(pred,obs,keys):
    """Same group-balanced 2D pixel objective for both observation rosters.
    Fixed missing row penalty; no invisible row invented or dropped in forward fit.
    """
    rr=[]
    for mode,rows in keys.items():
        g=[]
        for s in rows:
            a=pred[mode][str(s)];b=obs[mode][str(s)]
            assert b is not None
            g.extend([20.,20.]if a is None else np.asarray(a)-b)
        rr.extend(np.asarray(g)/np.sqrt(len(g)))
    return np.asarray(rr,float)
