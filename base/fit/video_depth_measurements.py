"""Small CPU observation operators adapted from hair-from-video (MIT-0).

Source: https://github.com/tonakaitaberu/hair-from-video/tree/ee88a21d40c3ab304bf0fdc4224425c26cc5086f
scripts/depth.py (flow, sm, one) and scripts/field.py (Field.lift), pinned source
SHA256 dc7b6979ee911f04eecdd49540fb3976d7c7b0f43e27b4068facccafb5a37033
and dadf60eb2fcf02c8407a7baee434fb1ba40035a1848e58c90c8815fb19bf0f67.
Generalized for caller-supplied calibrated cameras, explicit training links and
visible masks. No camera fitter, segmentation, hidden depth, hull solver,
shape generation or automatic material-point identity claim. Use existing
calibrated_measurements.triangulate_track for robust sparse marked tracks.
"""
from collections.abc import Mapping, Sequence
import numpy as np
from scipy.spatial import cKDTree
try:
    from .calibrated_measurements import pixel_ray, projection_jacobian
except ImportError:
    from calibrated_measurements import pixel_ray, projection_jacobian


def _cv2():
    try:
        import cv2
    except ImportError as e:
        raise ImportError("adjacent DIS and flow sampling need optional OpenCV") from e
    return cv2


def _positive(x, label):
    if isinstance(x, (bool, np.bool_)):
        raise ValueError(f"{label} must be numeric")
    x = float(x)
    if not np.isfinite(x) or x <= 0:
        raise ValueError(f"{label} must be positive and finite")
    return x


def _int(x, label, minimum):
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)) or x < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return int(x)


def adjacent_dis_pair(frame_a, frame_b, *, color_order="RGB", finest_scale=0, preset=2):
    """Actual upstream adjacent forward/backward DIS, no global I/O or wrap.

    Frames: same H×W uint8 grayscale or H×W×3 uint8 RGB/BGR. Output two H×W×2
    float32 pixel displacements, indexed at native pixel centers. Upstream uses
    OpenCV DIS preset=2, finest_scale=0. Caller chooses thread count/storage
    precision; no frame retrieval, package install or hidden call.
    """
    cv = _cv2()
    a, b = np.asarray(frame_a), np.asarray(frame_b)
    if a.shape != b.shape or a.dtype != np.uint8 or b.dtype != np.uint8 or a.ndim not in (2, 3):
        raise ValueError("expected equal H×W uint8 frames")
    if min(a.shape[:2]) < 8 or (a.ndim == 3 and a.shape[2] != 3):
        raise ValueError("unsupported RGB/gray raster")
    if color_order not in ("RGB", "BGR"):
        raise ValueError("explicit RGB or BGR color convention required")
    sc = _int(finest_scale, "DIS finest scale", 0)
    p = _int(preset, "DIS preset", 0)
    if p not in (0, 1, 2):
        raise ValueError("DIS preset must be 0, 1 or 2")
    if a.ndim == 3:
        code = cv.COLOR_RGB2GRAY if color_order == "RGB" else cv.COLOR_BGR2GRAY
        a, b = cv.cvtColor(a, code), cv.cvtColor(b, code)
    dis = cv.DISOpticalFlow_create(p)
    dis.setFinestScale(sc)
    return dis.calc(a, b, None), dis.calc(b, a, None)


def _flow_field(field):
    f = np.asarray(field)
    if f.ndim != 3 or f.shape[2] != 2 or min(f.shape[:2]) < 2 or f.dtype.kind != "f":
        raise ValueError("flow must be H×W×2 floating point")
    return f


def _inside_index(q, shape):
    h, w = shape[:2]
    return np.isfinite(q).all(1) & (q[:, 0] >= 0) & (q[:, 0] <= w-1) & (q[:, 1] >= 0) & (q[:, 1] <= h-1)


def _chunk_size(x):
    n = _int(x, "chunk", 1)
    if n > 32760:
        raise ValueError("OpenCV remap chunk must be <=32760")
    return n


def _sample_index(field, q, chunk):
    """Upstream depth.sm: OpenCV bilinear samples in index-centered float32.
    Caller validates bounds; unsupported entries stay NaN (no border clamp).
    """
    cv = _cv2()
    q = np.asarray(q)
    f = _flow_field(field)
    good = _inside_index(q, f.shape)
    out = np.full((len(q), 2), np.nan, np.float32)
    f = np.asarray(f, np.float32)
    ids = np.flatnonzero(good)
    for start in range(0, len(ids), chunk):
        i = ids[start:start+chunk]
        z = np.asarray(q[i], np.float32)
        out[i] = cv.remap(f, z[None, :, 0], z[None, :, 1], cv.INTER_LINEAR)[0]
    return out, good & np.isfinite(out).all(1)


def sample_flow(field, xy, *, chunk=30000):
    """Sample displacements at canonical pixel-edge coordinates (i+.5,j+.5).

    Return float32 Nx2 and validity mask. Out-of-raster or non-finite samples
    are NaN. The caller should propagate validity, not replace missing flow by
    zero. The half-pixel conversion is performed exactly once.
    """
    n = _chunk_size(chunk)
    q = np.asarray(xy, float)
    if q.ndim != 2 or q.shape[1] != 2:
        raise ValueError("expected N×2 canonical pixel coordinates")
    return _sample_index(field, (q-.5).astype(np.float32), n)


def _mask_visible(mask, q):
    m = np.asarray(mask)
    if m.dtype != bool or m.ndim != 2 or not m.size:
        raise ValueError("visible support must be an explicit 2D boolean mask")
    good = _inside_index(q, m.shape)
    out = np.zeros(len(q), bool)
    # Match upstream guarded adapter: nearest native pixel center; half-index
    # ties use NumPy round-to-even. This is discrete mask support, not occlusion.
    if np.any(good):
        x, y = np.rint(q[good]).astype(np.intp).T
        out[good] = m[y, x]
    return out


def chain_visible_tracks(start_id, start_xy, paths, flows, visible_masks, *,
                         approved_frames, sample_hops=(3, 6, 9),
                         reciprocal_px=.6, chunk=30000):
    """Follow adjacent forward/backward flow only along explicit approved links.

    paths: sequence of explicit sequences *after* start_id, e.g.
      [[k+1,k+2,...], [k-1,k-2,...]], never inferred from numerical frame ID.
    flows[(a,b)] and flows[(b,a)]: caller-provided actual displacement fields;
    visible_masks[id]: observed visible same-instance mask for every traversed
    frame. approved_frames is the full permitted training roster, checked
    before accessing any flow; include intermediate frames, not just samples.
    No automatic cycle or wrap, no held frame read. Each sampled view unique.

    Returns view_ids, V×N×2 canonical xy (missing=NaN), V×N bool valid,
    reciprocal_max_px over the traversed valid path, and per-hop counts. A
    track stays missing once a hop is out-of-bounds/owner-missing/inconsistent.
    Only sampled views count as rays, not intermediate hops. Pixel centers are
    converted to upstream index coordinates internally for stable DIS parity.
    """
    lim = _positive(reciprocal_px, "reciprocal threshold")
    chunk = _chunk_size(chunk)
    hops = tuple(_int(v, "sampling hop", 1) for v in sample_hops)
    if not hops or tuple(sorted(set(hops))) != hops:
        raise ValueError("sample_hops must be strictly increasing positive integers")
    approved = set(approved_frames)
    if start_id not in approved or not isinstance(paths, Sequence) or not paths:
        raise ValueError("explicit training start and paths required")
    if not isinstance(flows, Mapping) or not isinstance(visible_masks, Mapping):
        raise ValueError("explicit flow link and visibility mappings required")
    seen = {start_id}
    sampled = []
    # Fail closed on entire roster before using visible masks or flow arrays.
    for path in paths:
        if not isinstance(path, Sequence) or len(path) > hops[-1]:
            raise ValueError("each explicit path must end by last requested sampling hop")
        prev = start_id
        path_seen = {start_id}
        for step, cur in enumerate(path, 1):
            if cur not in approved or cur in path_seen:
                raise ValueError("path contains an unapproved or repeated frame")
            path_seen.add(cur)
            if (prev, cur) not in flows or (cur, prev) not in flows:
                raise ValueError("missing approved adjacent reciprocal links")
            if cur not in visible_masks or prev not in visible_masks:
                raise ValueError("missing explicit visible frame mask")
            if step in hops:
                if cur in seen:
                    raise ValueError("duplicate sampled view identity")
                seen.add(cur)
                sampled.append(cur)
            prev = cur
    if start_id not in visible_masks:
        raise ValueError("missing start visibility")
    if not sampled:
        raise ValueError("no sampled views on explicit paths")
    x0 = np.asarray(start_xy, float)
    if x0.ndim != 2 or x0.shape[1] != 2 or not len(x0):
        raise ValueError("expected a nonempty N×2 start roster")
    start = (x0-.5).astype(np.float32)
    initial = _mask_visible(visible_masks[start_id], start)
    view_ids, xy, valid = [start_id], [np.where(initial[:, None], start.astype(float)+.5, np.nan)], [initial]
    reciprocal = [np.where(initial, 0., np.nan)]
    logs = []
    for path in paths:
        prev = start_id
        p = start.copy()
        ok = initial.copy()
        cumulative = np.zeros(len(p), float)
        for step, cur in enumerate(path, 1):
            f, h = _flow_field(flows[(prev, cur)]), _flow_field(flows[(cur, prev)])
            if f.shape[:2] != np.asarray(visible_masks[prev]).shape or h.shape[:2] != np.asarray(visible_masks[cur]).shape:
                raise ValueError("flow field/raster mismatch")
            # Sample all currently valid rows only; invalid rows are frozen.
            ids = np.flatnonzero(ok)
            v, g = _sample_index(f, p[ids], chunk)
            q = p[ids] + v
            g &= _inside_index(q, h.shape)
            g &= _mask_visible(visible_masks[cur], q)
            rev, g2 = _sample_index(h, q, chunk)
            err = np.linalg.norm(rev+v, axis=1)
            good = g & g2 & (err < lim)
            ok[ids] = good
            yes = ids[good]
            p[yes] = q[good]
            cumulative[yes] = np.maximum(cumulative[yes], err[good])
            logs.append({"from":prev, "to":cur, "hop":step, "entered":int(len(ids)),
                         "visible_bounds":int(g.sum()), "reciprocal_valid":int(good.sum())})
            if step in hops:
                view_ids.append(cur)
                xy.append(np.where(ok[:,None], p.astype(float)+.5, np.nan))
                valid.append(ok.copy())
                reciprocal.append(np.where(ok, cumulative, np.nan))
            prev = cur
    return {"view_ids":tuple(view_ids), "xy":np.stack(xy), "valid":np.stack(valid),
            "reciprocal_max_px":np.stack(reciprocal), "hops":logs}


def triangulate_ray_tracks(tracks, cameras, *, min_views=4, min_angle_deg=8.,
                           max_ray_condition=2500., max_mean_error_px=.7,
                           max_error_px=None, pixel_sigma_px=1.):
    """Vectorized upstream line-projector least squares for dense tracked pixels.

    Source-observed rays only; not nonlinear refinement and not proof of true
    correspondence. Checks true sampled visible count, largest *acute* ray
    separation (opposite collinear rays do not constrain depth), matrix rank/
    condition, positive perspective depth, actual exact reprojection. Rejected
    XYZ rows are NaN, reasons and attempted reprojection retained. A matrix
    condition is on sum(I-dd^T), not the condition of stacked line Jacobians.
    Optional nominal local XYZ standard deviations assume given pixel sigma
    and correct tracks/fixed cameras; they are not bounds on video drift.
    """
    nmin = _int(min_views, "min_views", 2)
    alpha = _positive(min_angle_deg, "min_angle_deg")
    condmax = _positive(max_ray_condition, "max_ray_condition")
    maelim = _positive(max_mean_error_px, "max_mean_error_px")
    errlim = np.inf if max_error_px is None else _positive(max_error_px, "max_error_px")
    sigma = _positive(pixel_sigma_px, "pixel_sigma_px")
    with np.errstate(over="ignore",under="ignore",invalid="ignore",divide="ignore"):
        precision = np.float64(1)/(np.float64(sigma)**2)
    if not np.isfinite(precision) or precision<=0:
        raise ValueError("pixel sigma scale is not representable")
    if alpha > 90 or condmax < 1:
        raise ValueError("acute angle <=90 and condition >=1 required")
    ids = tuple(tracks["view_ids"])
    q = np.asarray(tracks["xy"], float)
    used = np.asarray(tracks["valid"])
    if len(ids) != len(set(ids)) or q.ndim != 3 or q.shape[2] != 2 or q.shape[:2] != used.shape or len(ids) != len(q) or used.dtype != bool or not q.shape[1]:
        raise ValueError("malformed explicit sampled ray roster")
    if any(k not in cameras for k in ids) or not np.isfinite(q[used]).all():
        raise ValueError("missing calibrated camera or invalid visible coordinate")
    V, N = used.shape
    count = used.sum(0)
    origins = np.zeros((V,N,3),float);dirs = np.zeros_like(origins)
    A = np.zeros((N,3,3),float);b = np.zeros((N,3),float)
    for j,k in enumerate(ids):
        i = np.flatnonzero(used[j]);cam=cameras[k]
        if not len(i):
            continue
        h,w=cam.size
        if np.any((q[j,i,0]<0)|(q[j,i,0]>=w)|(q[j,i,1]<0)|(q[j,i,1]>=h)):
            raise ValueError("certified visible pixel outside camera raster")
        o,d = pixel_ray(cam,q[j,i]);H=np.eye(3)-d[:,:,None]*d[:,None,:]
        origins[j,i],dirs[j,i]=o,d
        A[i]+=H;b[i]+=o-d*np.einsum("ij,ij->i",d,o)[:,None]
    mindot=np.ones(N,float)
    for j in range(V):
        for k in range(j):
            m=used[j]&used[k]
            z=np.abs(np.einsum("ij,ij->i",dirs[j,m],dirs[k,m]))
            mindot[m]=np.minimum(mindot[m],z)
    angle=np.degrees(np.arccos(np.clip(mindot,0,1)))
    eig=np.linalg.eigvalsh(A)
    tol=np.maximum(1e-10,np.finfo(float).eps*max(3,V)*np.abs(eig[:,-1]))
    rank=(eig>tol[:,None]).sum(1)
    cond=np.divide(eig[:,-1],eig[:,0],out=np.full(N,np.inf),where=eig[:,0]>tol)
    reason=np.full(N,"insufficient_visible_views",dtype="<U40")
    m=count>=nmin;reason[m]="insufficient_acute_angle";m&=angle>=alpha
    reason[m]="rank_deficient";m&=rank==3
    reason[m]="ill_conditioned";m&=cond<=condmax
    reason[m]="invalid_projection"
    trial=np.full((N,3),np.nan)
    i=np.flatnonzero(m)
    if len(i):
        trial[i]=np.linalg.solve(A[i],b[i,:,None])[...,0]
    finite=m & np.isfinite(trial).all(1)
    valid=finite.copy()
    err=np.full((V,N),np.nan);info=np.zeros((N,3,3),float)
    for j,k in enumerate(ids):
        cam=cameras[k]
        idx=np.flatnonzero(finite&used[j]);X=trial[idx]
        if not len(idx):
            continue
        if cam.distance is not None:
            g=cam.distance-(X-np.asarray(cam.target))@np.asarray(cam.axes)[2]>0
            valid[idx[~g]]=False;idx=idx[g];X=X[g]
        if len(idx):
            xy,J,_=projection_jacobian(cam,X)
            a=np.linalg.norm(xy-q[j,idx],axis=1)
            err[j,idx]=a
            info[idx]+=np.einsum("nki,nkj->nij",J,J)*precision
    valid &= np.isfinite(np.where(used,err,0.)).all(0)
    mean=np.full(N,np.nan);maxerr=np.full(N,np.nan)
    i=np.flatnonzero(valid)
    if len(i):
        z=np.where(used[:,i],err[:,i],0.)
        mean[i]=z.sum(0)/count[i];maxerr[i]=z.max(0)
    reason[valid]="mean_reprojection"
    good=valid & (mean<maelim)
    reason[good]="max_reprojection";good &= maxerr<errlim
    reason[good]="accepted"
    xyz=np.where(good[:,None],trial,np.nan)
    nominal=np.full((N,3),np.nan)
    i=np.flatnonzero(good)
    if len(i):
        ev=np.linalg.eigvalsh(info[i]);valid_info=ev[:,0]>np.finfo(float).eps*max(3,V)*ev[:,-1]
        j=i[valid_info]
        if len(j):
            cov=np.linalg.inv(info[j]);nominal[j]=np.sqrt(np.maximum(0,np.diagonal(cov,axis1=1,axis2=2)))
    return {"accepted":good,"reason":reason,"xyz":xyz,"ray_count":count,"acute_angle_deg":angle,
            "ray_rank":rank,"ray_condition":cond,"mean_reprojection_px":mean,
            "max_reprojection_px":maxerr,"per_ray_reprojection_px":err,
            "nominal_xyz_sigma_m":nominal}


class VisibleDepthSupport:
    """Raw adaptation of upstream Field.lift for an observed projected cloud.

    No voxel occupancy or silhouette hull solver. The caller explicitly
    selects permitted cloud acquisition frames and provides only observed
    estimated world points (not hidden source truth). Positive perspective
    camera-axis depths or signed orthographic forward depth. Query returns
    counts, local source-frame diversity, front-depth cluster/spread, nominal
    raw ray position and reasons. Unsupported depths are NaN: *no interpolation,
    median rail smoothing, endpoint extrapolation or observed-shape claim*.
    """
    def __init__(self, points, source_frames, camera, *, allowed_source_frames):
        P=np.asarray(points,float);f=np.asarray(source_frames)
        if P.ndim!=2 or P.shape[1]!=3 or f.shape!=(len(P),) or not np.isfinite(P).all():
            raise ValueError("expected finite estimated points plus source-frame roster")
        allowed=set(allowed_source_frames)
        if not allowed:
            raise ValueError("explicit approved source frame window required")
        keep=np.array([k in allowed for k in f],bool)
        P,f=P[keep],f[keep]
        self.camera=camera
        pixel_ray(camera,np.array([.5,.5])) # validate even an empty window
        delta=P-np.asarray(camera.target)
        z=-(delta@np.asarray(camera.axes)[2])
        if camera.distance is not None:
            z=z+camera.distance
            good=z>0
            P,f,z=P[good],f[good],z[good]
        if len(P):
            xy,_,_=projection_jacobian(camera,P)
            self.xy=xy;self.depth=z;self.frames=f
        else:
            self.xy=np.empty((0,2));self.depth=np.empty(0);self.frames=f
        self.tree=cKDTree(self.xy)
        self.source_count=len(P)

    def query(self, xy, *, radius_px=3., min_points=5, front_quantile=.12,
              depth_band_m=.012, min_front_points=1, min_source_frames=1,
              depth_interval_m=None, max_front_spread_m=None, visible=None):
        """Return per-query support and un-smoothed raw foreground estimate.

        Legacy upstream depth selection: sort eligible axis depths; anchor at
        integer order statistic floor(n*front_quantile); median of all depths
        below anchor+band. Explicit min_front_points/source-frame count and
        optional spread limit can make acceptance stricter; do not silently
        widen search or fill missing stations. visible is a caller-certified
        per-station bool array; no automatic owner association.
        """
        r=_positive(radius_px,"radius_px");band=_positive(depth_band_m,"depth_band_m")
        nmin=_int(min_points,"min_points",1);nf=_int(min_front_points,"min_front_points",1)
        nsrc=_int(min_source_frames,"min_source_frames",1)
        qq=float(front_quantile)
        if not np.isfinite(qq) or not 0<=qq<1:
            raise ValueError("front quantile is in [0,1)")
        spreadlim=np.inf if max_front_spread_m is None else _positive(max_front_spread_m,"max_front_spread_m")
        Q=np.asarray(xy,float)
        if Q.ndim!=2 or Q.shape[1]!=2:
            raise ValueError("expected N×2 target query")
        N=len(Q)
        vis=np.ones(N,bool)if visible is None else np.asarray(visible)
        if vis.shape!=(N,)or vis.dtype!=bool:
            raise ValueError("explicit visible station mask must be boolean N")
        interval=None
        if depth_interval_m is not None:
            interval=np.asarray(depth_interval_m,float)
            if interval.shape==(2,):
                interval=np.broadcast_to(interval,(N,2))
            if interval.shape!=(N,2)or not np.isfinite(interval).all()or np.any(interval[:,0]>=interval[:,1]):
                raise ValueError("depth interval is finite ordered pair or N×2")
        h,w=self.camera.size;inview=np.isfinite(Q).all(1)&(Q[:,0]>=0)&(Q[:,0]<w)&(Q[:,1]>=0)&(Q[:,1]<h)
        raw=np.zeros(N,int);eligible=raw.copy();front=raw.copy();frames=raw.copy()
        local_spread=np.full(N,np.nan);front_spread=local_spread.copy();depth=local_spread.copy()
        reason=np.full(N,"out_of_view",dtype="<U40");reason[inview]="unqualified_visibility"
        idx=np.flatnonzero(inview&vis)
        for i,near in zip(idx,self.tree.query_ball_point(Q[idx],r)):
            raw[i]=len(near);reason[i]="insufficient_local_points"
            if not len(near):
                continue
            a=np.asarray(near,int)
            zz=self.depth[a]
            if interval is not None:
                m=(zz>interval[i,0])&(zz<interval[i,1]);a=a[m];zz=zz[m]
            eligible[i]=len(a)
            if raw[i]<nmin:
                continue
            reason[i]="insufficient_interval_points"
            if len(a)<nmin:
                continue
            ii=np.argsort(zz);zz=zz[ii];a=a[ii]
            local_spread[i]=zz[-1]-zz[0]
            sel=zz<zz[int(len(zz)*qq)]+band
            front[i]=int(sel.sum());frames[i]=len(set(self.frames[a[sel]].tolist()))
            front_spread[i]=float(np.ptp(zz[sel]))
            reason[i]="insufficient_foreground_points"
            if front[i]<nf:
                continue
            reason[i]="insufficient_source_frames"
            if frames[i]<nsrc:
                continue
            reason[i]="excess_foreground_spread"
            if front_spread[i]>spreadlim:
                continue
            depth[i]=float(np.median(zz[sel]));reason[i]="accepted"
        good=reason=="accepted";xyz=np.full((N,3),np.nan)
        if np.any(good):
            o,d=pixel_ray(self.camera,Q[good]);axis=-(d@np.asarray(self.camera.axes)[2]);assert np.all(axis>0)
            xyz[good]=o+d*(depth[good]/axis)[:,None]
        return {"accepted":good,"reason":reason,"xyz":xyz,"camera_axis_depth_m":depth,
                "raw_count":raw,"eligible_count":eligible,"foreground_count":front,
                "foreground_source_frames":frames,"local_depth_spread_m":local_spread,
                "foreground_depth_spread_m":front_spread}
