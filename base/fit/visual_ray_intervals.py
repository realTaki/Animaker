"""Optional observation-only visual-cone interval check, in calibrated Camera gauge.

A positive perspective ray and a caller-qualified target silhouette roster yield
a discrete feasible distance set, not observed surface depth or rail identity.
The bound, metric step and signed silhouette tolerance are explicit priors.
"""
from numbers import Integral, Real
import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates
from base.fit.calibrated_measurements import pixel_ray, projection_jacobian


def _xyz(a, name):
    x = np.asarray(a, dtype=float)
    if x.shape != (3,) or not np.isfinite(x).all():
        raise ValueError(f"{name} must be one finite xyz")
    return x


def positive_ray_box(origin, direction, lower, upper):
    """Original positive-ray slab intersection, with finite input guards.

    The direction is unit-length. Returns inclusive positive interval in metres
    for a non-tangent crossing, or None. Parallel outside axes reject.
    """
    c, d, lo, hi = (_xyz(x,n) for x,n in zip((origin,direction,lower,upper),
                                                ("origin","direction","lower","upper")))
    if np.any(lo>=hi) or not np.isclose(np.linalg.norm(d),1.,rtol=0.,atol=1e-10):
        raise ValueError("box must have positive extents and direction must be unit")
    a,b=0.,np.inf
    for j in range(3):
        if abs(d[j])<1e-14:
            if c[j]<lo[j] or c[j]>hi[j]:
                return None
            continue
        with np.errstate(over="ignore",invalid="ignore"):
            v=sorted([(lo[j]-c[j])/d[j],(hi[j]-c[j])/d[j]])
        if not np.isfinite(v).all():
            raise ValueError("unresolved positive ray-box interval")
        a=max(a,v[0]);b=min(b,v[1])
    return (float(a),float(b)) if b>a and np.isfinite(b) else None


def _runs(z, valid):
    ids=np.flatnonzero(valid)
    if not len(ids):return []
    groups=np.split(ids,np.flatnonzero(np.diff(ids)>1)+1)
    return [[float(z[i[0]]),float(z[i[-1]]),int(len(i))] for i in groups]


def visual_ray_intervals(query_camera, xy, lower, upper, views, *, step_m,
                         tolerance_px, max_narrow_width_m, max_samples=250_000):
    """Return sampled feasible camera-axis depth ranges for each query pixel.

    query_camera: existing calibrated perspective Camera (positive real rays).
    xy: N×2 original pixel-edge coordinates, pixel centres at (i+.5,j+.5).
    lower, upper: finite observed/prior world-space box bounds (metres).
    views: iterable of (already registered Camera, *isolated target* boolean
           full silhouette). Include only views where this target's full
           silhouette is qualified; an occluded visible-only mask would exclude
           legitimately hidden geometry and is not an appropriate cone.
    step_m: explicit grid step in query-camera-axis metric depth, not ray
           distance. tolerance_px: nonnegative allowable signed mask departure.
    max_narrow_width_m: threshold for marking a SINGLE range of >=2 samples as
           narrow feasible support (never a unique depth or a direct observation).

    Returns scalar/range dictionaries; no midpoint, surface, fit, or model.
    Coordinates outside raster support or behind a perspective camera reject.
    Query orthographic lines are deliberately excluded: no positive origin.
    The set is discrete, not proof between samples or true hidden surface.
    """
    lo,hi=_xyz(lower,"lower"),_xyz(upper,"upper")
    if np.any(lo>=hi):raise ValueError("box must have positive extents")
    if getattr(query_camera,"distance",None) is None:
        raise ValueError("query camera must be perspective for positive depth")
    xy=np.asarray(xy,float)
    if xy.ndim!=2 or xy.shape[1]!=2 or len(xy)==0 or not np.isfinite(xy).all():
        raise ValueError("expected finite N×2 query pixels")
    if not isinstance(max_samples,Integral) or isinstance(max_samples,(bool,np.bool_)) or not 0<max_samples<=1_000_000:
        raise ValueError("sample cap must be a bounded positive integer")
    if len(xy)>max_samples:raise ValueError("query roster exceeds sample cap")
    values=(step_m,tolerance_px,max_narrow_width_m)
    if not all(isinstance(v,Real) and not isinstance(v,(bool,np.bool_)) for v in values):
        raise ValueError("depth controls must be real scalars")
    step_m,tolerance_px,max_narrow_width_m=map(float,values)
    metrics=np.asarray([step_m,tolerance_px,max_narrow_width_m],float)
    if not np.isfinite(metrics).all() or step_m<=0 or tolerance_px<0 or max_narrow_width_m<=0:
        raise ValueError("invalid depth step, tolerance or narrow-width bound")
    inv=1./step_m
    if not np.isfinite(inv):raise ValueError("unresolved depth step")
    hq,wq=query_camera.size
    if np.any((xy[:,0]<0)|(xy[:,0]>=wq)|(xy[:,1]<0)|(xy[:,1]>=hq)):
        raise ValueError("query pixel outside original raster")
    c,d=pixel_ray(query_camera,xy)
    mult=-(d@np.asarray(query_camera.axes,float)[2])
    if np.any(mult<=0) or not np.isfinite(mult).all():
        raise ValueError("query rays must advance into perspective image")
    zlist=[];points=[];total=0
    for o,v,k in zip(c,d,mult):
        hit=positive_ray_box(o,v,lo,hi)
        if hit is None:
            z=np.empty(0,float)
        else:
            with np.errstate(over="ignore",invalid="ignore"):
                bounds=np.array([hit[0]*k*inv,hit[1]*k*inv])
            if not np.isfinite(bounds).all() or np.max(np.abs(bounds))>2**52:
                raise ValueError("sample grid depth is numerically unresolved")
            low,high=np.ceil(bounds[0]),np.floor(bounds[1])
            count=max(0,int(high-low+1))
            if total+count>max_samples:raise ValueError("ray sample cap exceeded")
            # Original source-backed 1mm procedure: inclusive integer grid.
            z=np.arange(low,high+1,dtype=float)/inv if count else np.empty(0,float)
            z=z[z>0]
        total+=len(z);zlist.append(z)
        points.append(o+v*(z/k)[:,None])
    P=np.vstack(points)
    if not np.isfinite(P).all():raise ValueError("nonfinite ray point")
    active=np.ones(len(P),bool);nviews=0
    for cam,mask in views:
        nviews+=1
        if nviews>512:raise ValueError("view roster exceeds bound")
        m=np.asarray(mask)
        if m.ndim!=2 or m.dtype!=bool or m.shape!=tuple(cam.size) or m.size>4_000_000 or not m.any():
            raise ValueError("expected nonempty target boolean mask in camera raster")
        ids=np.flatnonzero(active)
        if not len(ids):continue
        q=P[ids]
        if getattr(cam,"distance",None) is not None:
            front=(q-np.asarray(cam.target,float))@np.asarray(cam.axes,float)[2]<float(cam.distance)
            active[ids[~front]]=False
            ids=ids[front];q=q[front]
        if not len(ids):continue
        pixels,_,_=projection_jacobian(cam,q)
        pixels-=.5  # Camera pixel-edge units -> map_coordinates array-centre coordinates.
        h,w=m.shape
        inside=(pixels[:,0]>=0)&(pixels[:,0]<=w-1)&(pixels[:,1]>=0)&(pixels[:,1]<=h-1)
        sd=distance_transform_edt(m)-distance_transform_edt(~m)
        support=map_coordinates(sd,[pixels[:,1],pixels[:,0]],order=1,mode="constant",cval=-1e8)
        active[ids]&=inside&(support>=-tolerance_px)
    if not nviews:raise ValueError("at least one qualified view is required")
    rows=[];offset=0
    for z in zlist:
        valid=active[offset:offset+len(z)];offset+=len(z)
        runs=_runs(z,valid)
        width=(runs[0][1]-runs[0][0]+step_m) if len(runs)==1 and runs[0][2]>=2 else None
        narrow=width is not None and width<=max_narrow_width_m+1e-12
        if not len(z):status="outside_box"
        elif not runs:status="no_support"
        elif len(runs)>1:status="disjoint_support"
        elif width is None:status="single_sample"
        elif not narrow:status="broad_support"
        else:status="narrow_feasible_interval"
        rows.append({"sample_count":len(z),"feasible_sample_count":int(valid.sum()),
                     "feasible_intervals":runs,"single_width_m":width,
                     "interval_qualified":bool(narrow),"status":status})
    return {"rows":rows,"total_sample_count":len(P),"feasible_sample_count":int(active.sum()),
            "view_count":nviews,"depth_unit":"query_camera_axis_m",
            "scope":"discrete silhouette feasibility only, no unique or direct depth"}
