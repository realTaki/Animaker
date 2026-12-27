"""Conservative cross-section topology diagnostics from calibrated horizontal masks.

A continuous projection of a connected set onto a line is an interval.  A
verified gap in an isolated complete silhouette at one fixed world height can
therefore disprove the single-connected-section model.  Finite pixels,
uncertainty, occlusion, nonhorizontal cameras and incomplete semantic masks
make such evidence fallible.  This module reports unsupported model-class
evidence, not a unique 3-D reconstruction or an invented branched mesh.
"""
from dataclasses import dataclass
import math
import numpy as np
from scipy.ndimage import label, binary_dilation
from base.fit.mask_row_inverse import MaskView, Frame, _binary_mask, _int_range, _real_range, _readonly

@dataclass(frozen=True)
class SectionObservation:
    view: MaskView
    known: np.ndarray | None = None  # False = unknown/occluded, not background.
    def __post_init__(self):
        if not isinstance(self.view,MaskView):raise ValueError("expected validated MaskView")
        known=_readonly(np.ones(self.view.size,bool)) if self.known is None else _binary_mask(self.known,"known")
        if known.shape!=self.view.size:raise ValueError('known mask shape differs from observation')
        if np.any(self.view.mask & ~known):raise ValueError('positive mask must be known visible evidence')
        if not np.allclose(self.view.R[1],[0,0,1],atol=1e-5):raise ValueError('requires level Z-up camera')
        object.__setattr__(self,'known',known)

@dataclass(frozen=True)
class SectionConfig:
    rows:int=43
    resolution:int=128
    half_extent:float=.60 # grid in units of Frame.height; refuse boundary hits.
    vertical_slack_rows:int=1
    lateral_slack_pixels:int=1
    minimum_gap_pixels:int=3
    minimum_component_area:float=.00025 # normalized square length
    minimum_angle_deg:float=30.
    minimum_consecutive:int=3
    def __post_init__(self):
        _int_range(self.rows,10,1024,"rows");_int_range(self.resolution,32,512,"resolution")
        _int_range(self.vertical_slack_rows,0,16,"vertical_slack_rows")
        _int_range(self.lateral_slack_pixels,0,64,"lateral_slack_pixels")
        _int_range(self.minimum_gap_pixels,1,256,"minimum_gap_pixels")
        _int_range(self.minimum_consecutive,2,self.rows,"minimum_consecutive")
        _real_range(self.half_extent,1e-6,10.,"half_extent")
        _real_range(self.minimum_component_area,1e-12,4.*self.half_extent**2,"minimum_component_area")
        _real_range(self.minimum_angle_deg,1e-6,90.,"minimum_angle_deg")
        if self.rows*self.resolution**2>64_000_000:raise ValueError("section grid budget exceeds 64 million cells")

def _row_evidence(obs,z,grid_step,cfg):
    v=obs.view;H,W=v.size
    with np.errstate(over="ignore",invalid="ignore"):
        rr=H/2-v.scale*(z-v.target[2])-.5
    if not np.isfinite(rr):raise ValueError("nonfinite vertical camera projection")
    # Out-of-frame rows are unknown. Do not convert huge finite coordinate
    # values to a fixed-width integer or attempt indexing before clipping.
    if rr<-.5 or rr>H-.5:return None
    row=int(round(rr));lo=row-cfg.vertical_slack_rows;hi=row+cfg.vertical_slack_rows
    if lo<0 or hi>=H:return None
    positive=v.mask[lo:hi+1].any(axis=0)
    # union across neighboring rows: conservative envelope at the query height.
    # any unknown pixel is allowed.  Never constrain an occluded ray as empty.
    allowed=(v.mask[lo:hi+1]|~obs.known[lo:hi+1]).any(axis=0)
    complete=bool(obs.known[lo:hi+1].all())
    # Dilate for stated pixel uncertainty + grid-cell radius; do not create
    # false disconnected components simply because the grid samples centers.
    radius=v.scale*grid_step/math.sqrt(2.)
    if not np.isfinite(radius):raise ValueError("nonfinite projected grid radius")
    # Radius >= W-1 analytically covers the entire row iff any pixel is
    # allowed; avoid allocating a structuring element proportional to a
    # potentially astronomical physical scale.
    if radius+cfg.lateral_slack_pixels>=W-1:
        allowed=np.full_like(allowed,bool(allowed.any()))
    else:
        dilation=cfg.lateral_slack_pixels+int(math.ceil(radius))
        if dilation>=W-1:allowed=np.full_like(allowed,bool(allowed.any()))
        elif dilation:allowed=binary_dilation(allowed,structure=np.ones(2*dilation+1,bool))
    # Witness: observed occupied columns on BOTH sides of a confirmed
    # background gap which remains after conservative dilation.
    pos=np.flatnonzero(positive);witness=False
    if len(pos)>1:
        gaps=~allowed[pos[0]:pos[-1]+1]
        lengths=np.diff(np.r_[0,np.flatnonzero(np.diff(gaps.astype(int)))+1,len(gaps)])
        # each contiguous True run of the gap vector
        starts=np.r_[0,np.flatnonzero(np.diff(gaps.astype(int)))+1]
        witness=bool(np.any(lengths[gaps[starts]]>=cfg.minimum_gap_pixels))
    return dict(positive=bool(positive.any()),allowed=allowed,complete=complete,witness=witness)

def inspect_sections(observations,frame:Frame,config=SectionConfig()):
    """Report robust disconnected-section witnesses; do not use held/test views.

    For each height, intersect allowed 2-D strips back-projected from all mask
    rows. Missing/occluded pixels impose no negative evidence. A branch warning
    requires >=2 non-collinear observed gaps, >=2 sizeable grid components,
    complete (unoccluded) evidence in >=2 views, no clipping/inconsistency, and
    repeated adjacent heights. False negatives are accepted; a negative result
    is not proof of connectedness. See docs for assumptions.
    """
    if not isinstance(frame,Frame) or not isinstance(config,SectionConfig):raise ValueError("expected validated Frame and SectionConfig")
    if not all(isinstance(o,SectionObservation) for o in observations):raise ValueError("expected validated SectionObservations")
    if len(observations)<3 or not np.isfinite(frame.height) or frame.height<=0:raise ValueError('need >=3 calibrated observations and positive height')
    c=np.asarray(frame.center,float)
    if c.shape!=(3,) or not np.isfinite(c).all():raise ValueError('bad frame center')
    cfg=config;n=cfg.resolution;g=2*cfg.half_extent/n
    grid=(np.arange(n)+.5)*g-cfg.half_extent
    X,Y=np.meshgrid(grid,grid)
    with np.errstate(over="ignore",invalid="ignore"):
        xx=c[0]+X*frame.height;yy=c[1]+Y*frame.height
    if not (np.isfinite(xx).all() and np.isfinite(yy).all()):raise ValueError("nonfinite world grid")
    coord=[]
    for o in observations:
        v=o.view;W=v.size[1];r=v.R[0]
        with np.errstate(over="ignore",invalid="ignore"):
            u=W/2+v.scale*((xx-v.target[0])*r[0]+(yy-v.target[1])*r[1])
        if not np.isfinite(u).all():raise ValueError("nonfinite horizontal camera projection")
        off=(u<0)|(u>=W)
        i=np.zeros_like(u,dtype=np.intp);i[~off]=np.floor(u[~off]).astype(np.intp)
        coord.append((i,off))
    rows=[];run=best=0;ts=np.linspace(.025,.975,cfg.rows)
    max_cos=math.cos(math.radians(cfg.minimum_angle_deg))
    for t in ts:
        z=c[2]+frame.height*(.5-t);feasible=np.ones((n,n),bool);positive=complete=empty=avail=0;witness=[]
        for o,(i,off) in zip(observations,coord):
            ev=_row_evidence(o,z,g*frame.height,cfg)
            if ev is None:continue
            avail+=1;positive+=int(ev['positive']);complete+=int(ev['complete']);empty+=int(ev['complete'] and not ev['positive'])
            if ev['witness'] and ev['complete']:witness.append(o.view.R[0])
            # outside the image field is unknown, never evidence of emptiness.
            feasible &= ev['allowed'][np.clip(i,0,len(ev['allowed'])-1)] | off
        paired=any(abs(float(a@b))<=max_cos+1e-9 for i,a in enumerate(witness) for b in witness[i+1:])
        labs,nn=label(feasible,structure=np.ones((3,3),int));areas=np.bincount(labs.ravel(),minlength=nn+1)[1:]*g*g
        area_ok=int(np.count_nonzero(areas>=cfg.minimum_component_area))
        clipped=bool(feasible[[0,-1]].any() or feasible[:,[0,-1]].any())
        if empty and positive:status='inconsistent_empty_vs_positive'
        elif not positive:status='empty' if avail==len(observations) and empty==avail else 'unobserved'
        elif not feasible.any():status='inconsistent_no_section'
        elif clipped:status='unbounded_or_grid_clipped'
        elif paired and area_ok>=2 and complete>=2:status='disconnected_section_evidence'
        elif witness:status='one_or_ambiguous_gap'
        else:status='no_disconnected_section_evidence'
        run=run+1 if status=='disconnected_section_evidence' else 0;best=max(best,run)
        rows.append(dict(t=float(t),status=status,available_views=avail,positive_views=positive,
                         complete_views=complete,known_empty_views=empty,complete_gap_views=len(witness),
                         nonparallel_gap_pair=paired,component_count=area_ok,
                         component_areas=[float(a) for a in areas if a>=cfg.minimum_component_area],grid_boundary_hit=clipped))
    return dict(model_class='single_connected_section_unsupported' if best>=cfg.minimum_consecutive else 'single_section_not_disproved',
                longest_confirmed_run=best,minimum_confirmed_run=cfg.minimum_consecutive,
                rows=rows,assumption='complete isolated horizontal mask; unknown occlusion explicitly excluded; independent 3D truth not reconstructed')
