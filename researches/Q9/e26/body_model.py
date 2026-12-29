"""The estimator sees only the native local-region source prior, RGB observations and camera.
Three case-independent regional branch dictionaries; original global All_* targets omitted.
"""
from pathlib import Path
import numpy as np,json,hashlib,sys
D=Path(__file__).resolve().parent
R=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}')
sys.path.insert(0,str(R))
from base.qa.render_views import Camera,raster,clay,visible_edges
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
NAMES=['neck','upperarm','forearmhand','chest','waist','hip','upperleg','lowerlegfoot']
CLASSES=['Slim','Medium','Large']
# Native named GLB/FBX keys only. No measured target P or global All_* channels here.
GROUPS=[
 [['Neck_Slim'],['Neck_M'],[]],
 [['Shoulder_Slim','UpperArm_Slim'],['UppreArm_M'],['UpperArm_L']],
 [['LowerArm_Slim'],['LowerArm_M','Hand_M'],['LowerArm_L']],
 [['Chest_Slim'],['Chest_M'],['Chest_L']],
 [['Spine_Slim'],['Spine_M'],['Spine_L']],
 [['Hips_Slim'],[],['Hips_01_L','Hips_02_L']],
 [['UpperLeg_Slim'],['UpperLeg_M'],['UpperLeg_L']],
 [['Knee_Slim','LowerLeg_Slim','Foot_Slim','Toe_Slim'],['LowerLeg_M'],['LowerLeg_L']],
]
TARGET=[0.,.589,.034];SPAN=1.30;SIZE=(512,512);TRAIN=[0,90];HELD=[-35,35,-60,60,145]
def camera(y):return Camera(TARGET,SPAN,y,0,SIZE)
def group_positions(base,d,w):
    w=np.asarray(w,float)
    assert w.shape==(8,)and np.isfinite(w).all()and np.all((0<=w)&(w<=1))
    return base+np.einsum('k,kij->ij',w,d)
def render(P,F,y,extra=False):
    c=camera(y);q=c(P);hit,bc,dep=raster(q,F,c.size,one_sided=False)
    color=clay(P,F,hit,c)
    if extra:return color,dep,visible_edges(q,F,dep,.0005)
    return color

def rgb_mask(rgb):
    """From ordinary calibrated RGB, fixed nonbackground threshold, no triangle/owner/depth."""
    rgb=np.asarray(rgb)
    if rgb.shape!=(*SIZE,3)or rgb.dtype!=np.uint8:raise ValueError('expected exact 512 RGB')
    # Standard renderer background RGB250. Foreground warm-gray clay with R<=226.
    return np.any(rgb<240,axis=2)

def weights_for_class(kind,w):
    """Map 8 regional amplitudes to genuine native local source channels, no global keys."""
    if kind is None:return {}
    j=CLASSES.index(kind);out={}
    for c,r in zip(w,GROUPS):
        for n in r[j]:
            assert n not in out and not n.startswith('All_')
            out[n]=float(c)
    return out
