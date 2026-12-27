"""Original role-independent CPU research API for an isolated, vertically monotone tapered patch.

Inputs: calibrated orthographic binary masks (fit and disjoint validation), known Z-up.
Output: independent editable spline controls and indexed triangular mesh.
No source 3D coordinates, target asset, textures, character data, or learned model inputs.
This bounded method uses dense horizontal row supports, not a full differentiable renderer.
"""
from dataclasses import dataclass
import math
from numbers import Integral, Real
import time
import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import least_squares, lsq_linear
from scipy.special import logsumexp

def _binary_mask(value, name="mask"):
    """Accept bool or explicitly binary numeric data (0/1 or 0/255)."""
    a=np.asarray(value)
    if a.dtype.kind not in "buif" or not np.isfinite(a).all():
        raise ValueError(f"{name} must have finite bool or binary real values")
    if a.dtype.kind!="b":
        u=np.unique(a)
        if not (np.isin(u,[0,1]).all() or np.isin(u,[0,255]).all()):
            raise ValueError(f"{name} must use only 0/1 or 0/255")
    m=a.astype(bool,copy=True);m.flags.writeable=False;return m

def _int_range(v,lo,hi,name):
    if isinstance(v,(bool,np.bool_)) or not isinstance(v,Integral) or not lo<=v<=hi:
        raise ValueError(f"{name} must be an integer in [{lo},{hi}]")

def _real_range(v,lo,hi,name):
    if isinstance(v,(bool,np.bool_)) or not isinstance(v,Real) or not np.isfinite(v) or not lo<=v<=hi:
        raise ValueError(f"{name} must be a finite real in [{lo},{hi}]")

def _readonly(a):
    b=np.array(a,copy=True);b.flags.writeable=False;return b

@dataclass(frozen=True)
class MaskView:
    mask: np.ndarray
    R: np.ndarray       # row-major [right,up,toward_camera], all in world coordinates
    target: np.ndarray # camera target (world point)
    scale: float       # pixels/world unit
    name: str = ''
    def __post_init__(self):
        m=_binary_mask(self.mask);r=np.asarray(self.R,float);tar=np.asarray(self.target,float)
        if m.ndim!=2 or not m.any() or m.shape[0]<3 or m.shape[1]<3:
            raise ValueError("expected non-empty 2D mask")
        if m[[0,-1]].any() or m[:,[0,-1]].any(): raise ValueError("cropped mask; camera/framing must be repaired")
        if r.shape!=(3,3) or not np.isfinite(r).all() or not np.allclose(r@r.T,np.eye(3),atol=1e-6) or not np.isclose(np.linalg.det(r),1.,atol=1e-6): raise ValueError("camera R must be a right-handed orthonormal row basis")
        if tar.shape!=(3,) or not np.isfinite(tar).all():raise ValueError("invalid camera target")
        _real_range(self.scale,1e-12,1e12,"camera scale")
        object.__setattr__(self,'mask',m);object.__setattr__(self,'R',_readonly(r));object.__setattr__(self,'target',_readonly(tar))
    @property
    def size(self):return self.mask.shape

@dataclass(frozen=True)
class Frame:
    center: np.ndarray
    height: float
    def __post_init__(self):
        c=np.asarray(self.center,float)
        if c.shape!=(3,) or not np.isfinite(c).all():raise ValueError("frame center must be finite length-3 array")
        _real_range(self.height,1e-12,1e12,"frame height")
        object.__setattr__(self,'center',_readonly(c))

@dataclass(frozen=True)
class PatchConfig:
    rings: int=32
    sides: int=12
    rows: int=43
    sigma: float=.0075          # normalized support residual length
    softmax_temp: float=.001     # normalized soft-max smoothing
    nfev: int=80
    min_validation_gain: float=.01
    gap_pixels: int=3             # step >3 means at least 3 missing pixels between occupied columns
    blend_grid: tuple=(0.,.25,.5,.75,1.)
    def __post_init__(self):
        _int_range(self.rings,4,1024,"rings");_int_range(self.sides,6,256,"sides")
        _int_range(self.rows,10,1024,"rows");_int_range(self.nfev,1,10000,"nfev")
        _int_range(self.gap_pixels,1,128,"gap_pixels")
        if self.rings*self.sides>65536 or self.rows*self.sides>65536:raise ValueError("mesh/support sample budget exceeds 65536")
        _real_range(self.sigma,1e-8,10.,"sigma");_real_range(self.softmax_temp,1e-8,10.,"softmax_temp")
        _real_range(self.min_validation_gain,0.,1.,"min_validation_gain")
        try:g=tuple(self.blend_grid)
        except TypeError as e:raise ValueError("blend_grid must be a sequence") from e
        if not 1<=len(g)<=64:raise ValueError("blend_grid must have 1..64 values")
        for v in g:_real_range(v,0.,1.,"blend_grid value")
        if g[0]!=0 or any(x>=y for x,y in zip(g,g[1:])):raise ValueError("blend_grid must strictly increase from 0")
        object.__setattr__(self,'blend_grid',tuple(float(v) for v in g))

def orbit_basis(yaw_deg,elev_deg=0.):
    a,e=np.radians([yaw_deg,elev_deg]);r=np.array([np.cos(a),np.sin(a),0]);d=np.array([np.sin(a)*np.cos(e),-np.cos(a)*np.cos(e),np.sin(e)]);return np.stack([r,np.cross(d,r),d])

def _is_horizontal(v):
    return np.allclose(v.R[1],[0,0,1],atol=1e-5)

def _signed_cardinal(fit_views,axis,sign):
    candidates=[v for v in fit_views if _is_horizontal(v) and np.allclose(v.R[0],np.eye(3)[axis]*sign,atol=1e-5)]
    if not candidates:raise ValueError(f"need calibrated horizontal axis {axis} camera with sign {sign}")
    return candidates[0]

def infer_frame(fit_views):
    """Infer center/height from four cardinal visible masks and exact camera metadata only."""
    vals=[[],[],[]]
    for ax in (0,1):
        for sign in (1,-1):
            v=_signed_cardinal(fit_views,ax,sign);H,W=v.size;y,x=np.where(v.mask)
            vals[ax].extend((v.target[ax]+sign*(x+.5-W/2)/v.scale).tolist())
            vals[2].extend((v.target[2]+(H/2-y-.5)/v.scale).tolist())
    lo=np.array([min(v) for v in vals]);hi=np.array([max(v) for v in vals])
    h=hi[2]-lo[2]
    if not np.isfinite(h) or h<=0:raise ValueError("degenerate observed height")
    return Frame((lo+hi)/2,float(h))

def _bs(t,n=6):
    K=np.r_[[0]*4,np.linspace(0,1,n-2)[1:-1],[1]*4]
    return BSpline.design_matrix(np.clip(t,0,1),K,3).toarray()

BND_LO=np.array([-1.]*12+[.006]*10+[-math.pi]*4);BND_HI=np.array([1.]*12+[.65]*10+[math.pi]*4)
Q_SCALE=np.array([.35]*12+[.15]*10+[1.2]*4)

def continuous_patch(q,t,phi,derivative=False):
    """Evaluate one tapered patch, x/y center splines, width/depth with terminal zero, smooth axial twist.
    q[0:6]&[6:12] x/y; [12:17]&[17:22] positive width/depth; [22:26] twist radians.
    t=0 root, t=1 unique tip; normalized Z=.5−t. Inputs equal-size arrays.
    Returns normalized P and optional analytic dP/dq, not a source mesh lookup."""
    q=np.asarray(q,float);t=np.asarray(t,float);phi=np.asarray(phi,float)
    if q.shape!=(26,) or t.shape!=phi.shape or t.ndim!=1 or not t.size or not np.isfinite(q).all() or not np.isfinite(t).all() or not np.isfinite(phi).all() or (t<0).any() or (t>1).any():raise ValueError("invalid q/t/phi")
    if np.any(q[12:22]<=0):raise ValueError("width and depth control coefficients must be positive")
    b=_bs(t);bt=_bs(t,4);cf=np.cos(phi);sf=.76*np.sin(phi)+.24*np.sin(phi)**2
    cx=b@q[:6];cy=b@q[6:12];w=b[:,:5]@q[12:17];d=b[:,:5]@q[17:22];ang=bt@q[22:];c=np.cos(ang);s=np.sin(ang);u=cf*w;v=sf*d
    P=np.c_[cx+c*u-s*v,cy+s*u+c*v,.5-t]
    if not np.isfinite(P).all():raise ValueError("nonfinite patch point")
    if not derivative:return P
    J=np.zeros((len(t),3,26));J[:,0,:6]=b;J[:,1,6:12]=b
    J[:,0,12:17]=(c*cf)[:,None]*b[:,:5];J[:,1,12:17]=(s*cf)[:,None]*b[:,:5]
    J[:,0,17:22]=(-s*sf)[:,None]*b[:,:5];J[:,1,17:22]=(c*sf)[:,None]*b[:,:5]
    J[:,0,22:]=(-s*u-c*v)[:,None]*bt;J[:,1,22:]=(c*u-s*v)[:,None]*bt
    if not np.isfinite(J).all():raise ValueError("nonfinite patch derivative")
    return P,J

def tessellate_patch(q,frame,config=PatchConfig()):
    if not isinstance(frame,Frame) or not isinstance(config,PatchConfig):raise ValueError("expected validated Frame and PatchConfig")
    nr,ns=config.rings,config.sides
    t=np.r_[np.repeat(np.arange(nr)/nr,ns),1.];phi=np.r_[np.tile(np.linspace(0,2*np.pi,ns,endpoint=False),nr),0.]
    I=[]
    for i in range(nr-1):
        for j in range(ns):
            a=i*ns+j;b=i*ns+(j+1)%ns;c=a+ns;d=b+ns;I.extend([[a,c,b],[b,c,d]])
    for j in range(ns):I.append([(nr-1)*ns+j,nr*ns,(nr-1)*ns+(j+1)%ns])
    P=continuous_patch(q,t,phi)*frame.height+frame.center
    if not np.isfinite(P).all():raise ValueError("nonfinite world mesh")
    return P,np.asarray(I,np.int32)

def _slice_columns(v,z,radius=1):
    H,W=v.size
    with np.errstate(over="ignore",invalid="ignore"):
        rr=H/2-v.scale*(z-v.target[2])-.5
    if not np.isfinite(rr):raise ValueError("nonfinite vertical camera projection")
    if rr<-.5 or rr>H-.5:return []
    row=int(round(rr))
    if row<0 or row>=H:return []
    return [np.flatnonzero(v.mask[y]) for y in range(max(0,row-radius),min(H,row+radius+1))]

def initialize_from_masks(fit_views,frame):
    ts=np.linspace(.025,.975,40);z=frame.center[2]+frame.height*(.5-ts)
    vals=[]
    for ax in (0,1):
        m=_signed_cardinal(fit_views,ax,1);H,W=m.size;v=[]
        for zi in z:
            s=[x for x in _slice_columns(m,zi,2) if len(x)]
            if s:
                x=np.concatenate(s);a=((x+.5-W/2)/m.scale+(m.target-frame.center)@m.R[0])/frame.height
                v.append([(a.max()+a.min())/2,(a.max()-a.min())/2])
            else:v.append([np.nan,np.nan])
        v=np.asarray(v);ok=np.isfinite(v[:,0])
        if ok.sum()<10:raise ValueError("insufficient observed cardinal rows")
        vals.append(np.c_[np.interp(ts,ts[ok],v[ok,0]),np.interp(ts,ts[ok],v[ok,1])])
    b=_bs(ts);cx=np.linalg.lstsq(b,vals[0][:,0],rcond=None)[0];cy=np.linalg.lstsq(b,vals[1][:,0],rcond=None)[0]
    w=lsq_linear(b[:,:5],np.maximum(.01,vals[0][:,1]),bounds=(.007,.64)).x
    d=lsq_linear(b[:,:5],np.maximum(.01,vals[1][:,1])*1.1,bounds=(.007,.64)).x
    return np.clip(np.r_[cx,cy,w,d,np.zeros(4)],BND_LO+1e-5,BND_HI-1e-5)

def local_row_observations(fit_views,frame,config=PatchConfig()):
    """Known horizontal row extents in each mask. Multiple runs are reported, not silently invented or filled."""
    if not fit_views or any(not _is_horizontal(v) for v in fit_views):raise ValueError("row-support fit requires calibrated pitch-zero Z-up cameras; use pitched views for validation")
    ts=np.linspace(.025,.975,config.rows);dirs=[];vals=[];valid=[];signals=[]
    for v in fit_views:
        r=v.R[0];H,W=v.size;d=np.zeros((len(ts),2));ok=np.zeros(len(ts),bool);disjoint=np.zeros(len(ts),bool)
        for i,t in enumerate(ts):
            z=frame.center[2]+frame.height*(.5-t);ext=[];dis=[]
            for x in _slice_columns(v,z):
                if not len(x):continue
                u=((x+.5-W/2)/v.scale+(v.target-frame.center)@r)/frame.height
                ext.append([u.max(),-u.min()]);dis.append(bool(np.any(np.diff(x)>config.gap_pixels)))
            if ext:
                d[i]=np.median(ext,axis=0);ok[i]=True;disjoint[i]=sum(dis)>len(dis)/2
        if ok.sum()<10:raise ValueError(f"insufficient valid rows: {v.name}")
        dirs.append(np.stack([r,-r]));vals.append(d);valid.append(ok)
        signals.append(dict(name=v.name,eligible_rows=int(ok.sum()),disjoint_rows=int(disjoint.sum()),disjoint_t=ts[disjoint].tolist()))
    return ts,np.asarray(vals),np.asarray(valid),np.asarray(dirs),signals

def render_mask(P,I,view):
    """Pure CPU pixel-centre scan conversion, two-sided triangle union; not photorealistic."""
    H,W=view.size;P=np.asarray(P,float)
    with np.errstate(over="ignore",invalid="ignore"):
        u=(P-view.target)@view.R.T;xy=np.c_[W/2+view.scale*u[:,0],H/2-view.scale*u[:,1]]
    if not np.isfinite(xy).all():raise ValueError("nonfinite mesh camera projection")
    mask=np.zeros((H,W),bool)
    for tri in I:
        A,B,C=xy[tri];x0=max(0,int(np.floor(min(A[0],B[0],C[0]))));x1=min(W-1,int(np.ceil(max(A[0],B[0],C[0]))));y0=max(0,int(np.floor(min(A[1],B[1],C[1]))));y1=min(H-1,int(np.ceil(max(A[1],B[1],C[1]))))
        if x0>x1 or y0>y1:continue
        den=(B[1]-C[1])*(A[0]-C[0])+(C[0]-B[0])*(A[1]-C[1])
        if abs(den)<1e-10:continue
        xx,yy=np.meshgrid(np.arange(x0,x1+1)+.5,np.arange(y0,y1+1)+.5)
        a=((B[1]-C[1])*(xx-C[0])+(C[0]-B[0])*(yy-C[1]))/den
        b=((C[1]-A[1])*(xx-C[0])+(A[0]-C[0])*(yy-C[1]))/den;c=1-a-b
        mask[y0:y1+1,x0:x1+1]|=(a>=-1e-8)&(b>=-1e-8)&(c>=-1e-8)
    return mask

def mask_iou(a,b):
    n=np.count_nonzero(a|b)
    return float(np.count_nonzero(a&b)/n) if n else 1.

def validation_score(q,frame,views,config):
    P,I=tessellate_patch(q,frame,config);return float(np.mean([mask_iou(render_mask(P,I,v),v.mask) for v in views]))

def fit_patch(fit_views,validation_views,config=PatchConfig()):
    """Main mask-only API. Validation must be nonempty, disjoint camera poses; never pass final test views.
    Returns q, mesh P/I, fit stats, validation blend, topology-ambiguity signals. No source geometry dependency."""
    if not validation_views:raise ValueError("separate validation mask views required")
    for a in fit_views:
        if any(np.allclose(a.R,b.R,atol=1e-7) and np.allclose(a.target,b.target,atol=1e-7) and np.isclose(a.scale,b.scale) for b in validation_views):
            raise ValueError("validation camera duplicates fit camera")
    frame=infer_frame(fit_views);q0=initialize_from_masks(fit_views,frame)
    ts,Y,OK,D,signals=local_row_observations(fit_views,frame,config)
    Pphi=np.linspace(0,2*np.pi,config.sides,endpoint=False);T=np.repeat(ts,len(Pphi));Phi=np.tile(Pphi,len(ts));ns=len(Pphi);yv=Y[OK].ravel();last=[None,None,None]
    TWI=np.array([[1.,-2,1,0],[0,1,-2,1]])
    def rj(q):
        if last[0] is not None and np.array_equal(q,last[0]):return last[1],last[2]
        p,j=continuous_patch(q,T,Phi,True);p=p.reshape(len(ts),ns,3);j=j.reshape(len(ts),ns,3,26)
        l=np.einsum('krc,tpc->ktrp',D,p)/config.softmax_temp;L=logsumexp(l,axis=3);w=np.exp(l-L[...,None]);h=L*config.softmax_temp
        J=np.einsum('ktrp,krc,tpci->ktri',w,D,j)/config.sigma
        rd=.85*(h[OK].ravel()-yv)/config.sigma;Jd=.85*J[OK].reshape(-1,26)
        rp=.40*(q-q0)/Q_SCALE;jp=.40*np.diag(1/Q_SCALE)
        tw=np.zeros((2,26));tw[:,22:]=.3*TWI
        R=np.r_[rd,rp,.3*TWI@q[22:]];jac=np.vstack([Jd,jp,tw]);last[:]=[q.copy(),R,jac];return R,jac
    rf=lambda q:rj(q)[0];jf=lambda q:rj(q)[1]
    j0=jf(q0);fd=np.zeros_like(j0)
    for k in range(26):
        v=np.zeros(26);v[k]=1e-6;fd[:,k]=(rf(q0+v)-rf(q0-v))/(2e-6)
    je=float(np.max(abs(fd-j0)))
    if je>=1e-4:raise RuntimeError(f"FD Jacobian gate failed {je}")
    n=len(yv)
    def rho(s):
        a=np.sqrt(1+s[:n]/(1.5**2));r=np.empty((3,len(s)))
        r[0,:n]=2*(1.5**2)*(a-1);r[1,:n]=1/a;r[2,:n]=-.5/(1.5**2*a**3);r[0,n:]=s[n:];r[1,n:]=1;r[2,n:]=0;return r
    t1=time.monotonic()
    r=least_squares(rf,q0,jac=jf,bounds=(BND_LO,BND_HI),loss=rho,max_nfev=config.nfev,ftol=1e-8,gtol=1e-8,xtol=1e-8)
    elapsed=time.monotonic()-t1
    # Blend q-only correction selected exclusively on observed separated validation (never held truth).
    scores=[]
    for a in config.blend_grid:
        q=q0*(1-a)+r.x*a;scores.append((float(a),validation_score(q,frame,validation_views,config)))
    l,s=max(scores,key=lambda z:z[1]);l=l if s>=scores[0][1]+config.min_validation_gain else 0.
    q=q0*(1-l)+r.x*l;P,I=tessellate_patch(q,frame,config)
    return dict(q=q,initial_q=q0,row_fit_q=r.x,frame=frame,P=P,I=I,lambda_selected=float(l),validation_scores=scores,seconds=elapsed,nfev=r.nfev,jac_fd_max_abs=je,support_rows=n//2,topology_signals=signals,status=r.status)
