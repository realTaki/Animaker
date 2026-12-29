"""Known actual source-only neutral native body and local hand/forearm basis.
Ordinary RGB section observations at fixed actual camera directions and world station slabs.
No actual target author XYZ/identity or target part masks.
"""
from pathlib import Path
import sys,json,hashlib,numpy as np,cv2
from PIL import Image
D=Path(__file__).resolve().parent;R=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(R))
from base.qa.render_views import Camera,raster,clay,visible_edges
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
KEYS=['Hand_M','LowerArm_M','LowerArm_Slim','LowerArm_L'];SIZE=(512,512)
GAUGE={'A':([0,.589,.034],1.30),'B':([.480,1.015,.006],.30)}
VIEWS={'front':0.,'top':90.};STATIONS=[.365,.395,.425,.445,.465,.485,.505,.525,.543,.555,.565,.575,.582];HALFSLAB=.0015
def camera(arm,view):
    t,span=GAUGE[arm];return Camera(t,span,0,VIEWS[view],SIZE)
def foreground(rgb):
    q=np.asarray(rgb)
    if q.shape!=(*SIZE,3)or q.dtype!=np.uint8:raise ValueError('actual fixed uint8 RGB grade required')
    return np.any(q<240,axis=2)
def measure(rgb,cam):
    """Fixed calibrated world X slab, median across actual pixel center columns.
    Outer up-coordinate lower/upper and occupied transverse thickness, all mm.
    Ordinary tooth/finger separations included in occupied thickness, not hidden geometry.
    """
    m=foreground(rgb);H,W=m.shape;s=H/cam.span
    x=cam.target@cam.axes[0]+(np.arange(W)+.5-W/2)/s;up=cam.target@cam.axes[1];out={}
    for q in STATIONS:
        col=np.flatnonzero(abs(x-q)<=HALFSLAB);rows=[];clipped=False
        for i in col:
            y=np.flatnonzero(m[:,i])
            if len(y):
                clipped|=bool(y[0]==0 or y[-1]==H-1)
                rows.append([(up+(H/2-(y[-1]+1))/s)*1000,(up+(H/2-y[0])/s)*1000,len(y)/s*1000])
        valid=bool(len(col)>0 and len(rows)==len(col) and not clipped and col.min()>0 and col.max()<W-1)
        out[str(q)]={'physicalSlabColumns':len(col),'actualVisibleColumns':len(rows),'actualTransverseClipping':clipped,'qualified':valid,'observedOuterLowHighTotalThicknessMM':np.median(rows,axis=0).tolist() if valid else None}
    return out
def render(p,F,cam,extra=False):
    xyz=cam(p);hit,bc,dep=raster(xyz,F,cam.size,one_sided=False);rgb=clay(p,F,hit,cam)
    if extra:return {'rgb':rgb,'hit':hit,'dep':dep,'wire':visible_edges(xyz,F,dep,.0004)}
    return rgb
def points(base,D,k,w):
    assert (k is None and w==0)or(k in KEYS and 0<=w<=1)
    return base if k is None else base+w*D[KEYS.index(k)]
def border_ok(rgb,arm):
    m=foreground(rgb)
    # B is intentional forearm crop at low X only outside all measured stations.
    return not (m[0].any()or m[-1].any()or m[:,-1].any()or(arm=='A'and m[:,0].any()))
