"""Small measurement bridge from registered cameras to editable geometric controls.

Use existing base.qa.render_views.Camera coordinates: +Y world up, a camera's
axes are right/up/back (rows); image x right, y down; raster pixel (i,j) lives
at (i+.5,j+.5). A source pixel is not a 3-D correspondence by itself: callers
supply stable semantic/material station identities and explicit visibility.
No camera fitting, segmentation, track matching, silhouette identity inference,
mesh generation or clearance solver.
"""
import numpy as np
from scipy.optimize import least_squares

VISIBLE = "visible"
_VISIBILITY = {VISIBLE, "occluded", "ambiguous", "unknown", "out_of_view"}


def _real(x, name, shape=None):
    a = np.asarray(x)
    if a.dtype.kind not in "fiu":
        raise ValueError(f"{name} must contain real numbers")
    a = a.astype(float)
    if (shape is not None and a.shape != shape) or not np.isfinite(a).all():
        raise ValueError(f"{name} must have finite expected dimensions")
    return a


def _scalar(x, name, low, *, strict=False):
    v = _real(x, name)
    if v.ndim or (v <= low if strict else v < low):
        raise ValueError(f"invalid {name}")
    return float(v)


def _camera(cam):
    """Validate the public attributes of the existing Camera, not another pose convention."""
    a = _real(cam.axes, "camera axes", (3, 3))
    t = _real(cam.target, "camera target", (3,))
    if not np.allclose(a @ a.T, np.eye(3), rtol=0, atol=1e-8) or np.linalg.det(a) < 1 - 1e-8:
        raise ValueError("camera axes must form a right-handed orthonormal frame")
    sz = np.asarray(cam.size)
    if sz.shape != (2,) or sz.dtype.kind not in "iu" or np.any(sz <= 0):
        raise ValueError("Camera.size must be (height, width), positive integers")
    h, w = map(int, sz)
    s = h / _scalar(cam.span, "camera span", 0, strict=True)
    if not np.isfinite(s) or s<=0:
        raise ValueError("unresolved camera scale")
    dist = None if cam.distance is None else _scalar(cam.distance, "camera distance", 0, strict=True)
    return a, t, s, np.array([w/2, h/2]), dist, (h, w)


def projection_jacobian(cam, points):
    """World points -> (image xy, dxy/dworld_xyz, renderer nearness).

    Exact existing Camera orthographic or perspective projection. Accepts N×3
    or a single xyz. Nearness is q_z (orthographic), D/(D-q_z) (perspective).
    It is NOT a metric distance in perspective; compare only compatible camera
    outputs. Reject points on/behind the perspective camera plane.
    """
    p = _real(points, "world points")
    if p.ndim not in (1, 2) or p.shape[-1] != 3 or not p.size:
        raise ValueError("expected xyz or N×3 world points")
    one = p.ndim == 1
    p = np.atleast_2d(p)
    a, t, s, center, dist, _ = _camera(cam)
    q = (p - t) @ a.T
    plane_xy = q[:, :2] * [1, -1]
    js = a[:2] * np.array([[1], [-1]])
    if dist is None:
        xy = center + plane_xy*s
        J = np.broadcast_to(s*js, (len(p), 2, 3)).copy()
        near = q[:, 2]
    else:
        d = dist - q[:, 2]
        if np.any(d <= 0):
            raise ValueError("point on or behind perspective camera")
        near = dist/d
        sc = s*near
        xy = center + plane_xy*sc[:, None]
        # derivative of scale d(D/(D-qz))/dP = near/(D-qz)*back
        J = sc[:, None, None]*(js[None] + plane_xy[..., None]*a[2][None, None]/d[:, None, None])
    if not np.isfinite(xy).all() or not np.isfinite(J).all() or not np.isfinite(near).all():
        raise ValueError("unresolved projection")
    return (xy[0], J[0], near[0]) if one else (xy, J, near)


def pixel_ray(cam, xy):
    """Calibrated pixel -> (origins, unit directions towards model).

    Orthographic yields an infinite line through the target plane; its origin
    is not a real camera position and negative line parameters are allowed.
    Perspective origin is the real calibrated camera; positive distances only.
    The output is neither a depth estimate nor evidence of source visibility.
    """
    p = _real(xy, "image xy")
    if p.ndim not in (1, 2) or p.shape[-1] != 2 or not p.size:
        raise ValueError("expected xy or N×2 image coordinates")
    one = p.ndim == 1
    p = np.atleast_2d(p)
    a, t, s, center, dist, _ = _camera(cam)
    q = (p-center)/s
    plane = t+q[:, :1]*a[0]-q[:, 1:]*a[1]
    if dist is None:
        o = plane
        d = np.broadcast_to(-a[2], (len(p), 3)).copy()
    else:
        o = np.broadcast_to(t + dist*a[2], (len(p), 3)).copy()
        d = plane-o
        length = np.linalg.norm(d, axis=1)
        if np.any(length<=0) or not np.isfinite(length).all():
            raise ValueError("unresolved perspective ray")
        d /= length[:, None]
    if not np.isfinite(o).all() or not np.isfinite(d).all():
        raise ValueError("unresolved camera ray")
    return (o[0], d[0]) if one else (o, d)


def pixel_support(xy, valid_mask, *, owner_map=None, expected_owner=None):
    """Qualify observations on an already registered discrete visible mask.

    With owner_map, caller supplies the expected source-visible component/part
    identity at every station (scalar or N values), not candidate-derived IDs.
    Floored raster pixel indexing follows the half-pixel center convention.
    Return bool N and status list. This is a discrete support check, not a
    continuous depth or visibility oracle for arbitrary subpixel geometry.
    """
    xy = _real(xy, "image xy")
    if xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError("expected N×2 image observations")
    m = np.asarray(valid_mask)
    if m.ndim != 2 or not m.size or m.dtype != bool:
        raise ValueError("valid mask must be a nonempty 2D boolean array")
    if (owner_map is None) != (expected_owner is None):
        raise ValueError("owner map and expected owner must be supplied together")
    if owner_map is not None:
        owner = np.asarray(owner_map)
        want = np.asarray(expected_owner)
        if owner.shape != m.shape or owner.dtype.kind not in "iu" or want.dtype.kind not in "iu" or want.ndim>1 or (want.ndim and want.shape!=(len(xy),)) or np.any(want<0):
            raise ValueError("invalid integer target-owner roster")
        want = np.broadcast_to(want, (len(xy),))
    h, w = m.shape
    inview = (xy[:, 0]>=0)&(xy[:, 0]<w)&(xy[:, 1]>=0)&(xy[:, 1]<h)
    status = np.full(len(xy), "out_of_view", dtype=object)
    ids = np.flatnonzero(inview)
    if len(ids):
        x, y = np.floor(xy[ids]).astype(np.intp).T
        status[ids] = np.where(m[y,x], VISIBLE, "unknown")
        if owner_map is not None:
            bad = m[y,x] & (owner[y,x]!=want[ids])
            status[ids[bad]] = "owner_mismatch"
    return status==VISIBLE, status.tolist()


def _observability(A):
    if not np.isfinite(A).all():
        raise ValueError("nonfinite physical measurement matrix")
    s = np.linalg.svd(A, compute_uv=False)
    if not len(s) or s[0]<=0 or not np.isfinite(s).all():
        return 0, None, s.tolist()
    rank = int(np.sum(s > np.finfo(float).eps*max(A.shape)*s[0]))
    return rank, float(s[0]/s[-1]) if rank==3 else None, s.tolist()


def triangulate_track(observations, *, min_angle_deg, max_condition, max_rms_px,
                      max_error_px, min_views=2, pixel_transition_sigma=2., max_nfev=40):
    """Absolute single homologous point from caller-certified visible pixel rows.

    Each row: {view_id, camera, visibility, xy, sigma_px}. Excluded rows may
    omit an unknown xy; their visibility reason remains in the report. Duplicate
    view IDs reject. No automatic association, no native mesh input, no prior.
    Initial solution is a data-only weighted line intersection. Exact projection
    residuals use robust soft-L1 refinement; acceptance also checks nominal
    unregularized pixel Jacobian rank/condition and observed residuals. All point
    rejection states omit xyz. Uncertainty is the *local nominal* inverse
    information matrix (specified pixel sigma, fixed cameras and correct track),
    not a statistical bound for unmodelled camera/identity drift.
    """
    angle_limit = _scalar(min_angle_deg, "minimum acute angle", 0, strict=True)
    if angle_limit>90:
        raise ValueError("acute ray angle is at most 90 degrees")
    condlim = _scalar(max_condition, "maximum condition", 1)
    rmslim = _scalar(max_rms_px, "maximum RMS pixels", 0, strict=True)
    errlim = _scalar(max_error_px, "maximum error pixels", 0, strict=True)
    trans = _scalar(pixel_transition_sigma, "robust transition sigma", 0, strict=True)
    if (not isinstance(min_views, (int,np.integer)) or isinstance(min_views,(bool,np.bool_)) or min_views<2 or
        not isinstance(max_nfev,(int,np.integer)) or isinstance(max_nfev,(bool,np.bool_)) or max_nfev<1):
        raise ValueError("min_views≥2 and positive integer max_nfev required")
    if not isinstance(observations, (list,tuple)) or not observations:
        raise ValueError("expected explicit observation roster")
    rows=[]; used=[]; seen=set()
    for ob in observations:
        if not isinstance(ob,dict) or not isinstance(ob.get("view_id"),str) or not ob["view_id"] or ob["view_id"] in seen:
            raise ValueError("each observation needs a unique nonempty view_id")
        seen.add(ob["view_id"])
        state=ob.get("visibility")
        if state not in _VISIBILITY:
            raise ValueError("explicit qualified visibility state required")
        row={"view_id":ob["view_id"],"visibility":state}
        rows.append(row)
        if state != VISIBLE:
            continue
        cam=ob["camera"]
        xy=_real(ob["xy"],"visible pixel",(2,))
        sigma=_scalar(ob["sigma_px"],"pixel uncertainty",0,strict=True)
        with np.errstate(over="ignore",under="ignore",divide="ignore",invalid="ignore"):
            inv_sigma2=np.float64(1)/np.float64(sigma)**2
        if not np.isfinite(inv_sigma2) or inv_sigma2<=0:
            raise ValueError("unresolved pixel uncertainty scale")
        _,_,s,_,_,(h,w)=_camera(cam)
        if not (0<=xy[0]<w and 0<=xy[1]<h):
            raise ValueError("visible observation outside camera raster")
        o,d=pixel_ray(cam,xy)
        used.append((row,cam,xy,sigma,o,d,s))
    report={"status":"rejected","reason":None,"input_count":len(rows),"visible_count":len(used),"rows":rows}
    def reject(reason):
        report["reason"]=reason
        return report
    if len(used)<min_views:
        return reject("insufficient_visible_views")
    directions=np.stack([r[5] for r in used])
    # Acute angle of unoriented lines: opposite collinear views offer no depth.
    acute=np.degrees(np.arccos(np.clip(np.abs(directions@directions.T),0,1)))
    np.fill_diagonal(acute,0)
    maxangle=float(acute.max());report["max_acute_ray_angle_deg"]=maxangle
    A=[];b=[]
    # Data-only initializer: target-plane pixels-per-unit makes different gauges
    # comparable; exact perspective scale enters the subsequent reprojection fit.
    for _,cam,xy,sigma,o,d,s in used:
        H=(np.eye(3)-np.outer(d,d))*s/sigma
        A.append(H);b.append(H@o)
    A,b=np.vstack(A),np.concatenate(b)
    if not np.isfinite(A).all() or not np.isfinite(b).all():
        return reject("nonfinite_ray_initializer")
    rank,condition,sv=_observability(A)
    report.update(ray_rank=rank,ray_condition=condition,ray_singular_values=sv)
    if maxangle<angle_limit or rank!=3 or condition is None or condition>condlim:
        return reject("ray_geometry_unobservable")
    x0=np.linalg.lstsq(A,b,rcond=None)[0]
    # SciPy uses data-only residuals. A nonlinear trial behind a perspective
    # camera is not a valid measurement; surface this as a rejected track.
    def calc(x):
        residual=[];J=[]
        for _,cam,xy,sigma,_,_,_ in used:
            p,j,_=projection_jacobian(cam,x)
            residual.extend((p-xy)/sigma);J.extend(j/sigma)
        return np.asarray(residual),np.asarray(J)
    try:
        r0,j0=calc(x0)
    except ValueError:
        return reject("invalid_ray_seed")
    rrank,rcond,rsv=_observability(j0)
    report.update(seed_data_rank=rrank,seed_data_condition=rcond)
    if rrank!=3 or rcond is None or rcond>condlim:
        return reject("seed_projection_unobservable")
    try:
        sol=least_squares(lambda x:calc(x)[0],x0,jac=lambda x:calc(x)[1],
            loss="soft_l1",f_scale=trans,max_nfev=int(max_nfev))
        data,J=calc(sol.x)
    except (ValueError,FloatingPointError,np.linalg.LinAlgError):
        return reject("projection_refinement_invalid")
    report["solver_nfev"]=int(sol.nfev)
    if not sol.success or not np.isfinite(sol.x).all():
        return reject("projection_refinement_failed")
    rank,condition,sv=_observability(J)
    report.update(data_rank=rank,data_condition=condition,data_singular_values=sv)
    if rank!=3 or condition is None or condition>condlim:
        return reject("projection_unobservable")
    errors=[];weights=[]
    for row,cam,xy,sigma,o,d,s in used:
        p,_,_=projection_jacobian(cam,sol.x)
        error=float(np.linalg.norm(p-xy))
        along=float((sol.x-o)@d)
        row.update(residual_xy_px=(p-xy).tolist(),error_px=error,ray_parameter_world=along)
        if cam.distance is not None and along<=0:
            return reject("behind_camera")
        errors.append(error);weights.append(1/sigma**2)
    errors=np.asarray(errors);weights=np.asarray(weights)
    report.update(weighted_rms_px=float(np.sqrt(np.average(errors**2,weights=weights))),
                  max_error_px=float(errors.max()))
    if report["weighted_rms_px"]>rmslim or report["max_error_px"]>errlim:
        return reject("reprojection_gate")
    # Compute inverse information via SVD rather than normal-equation squaring
    # for better numerical stability. This is conditional local covariance.
    _,s,Vt=np.linalg.svd(J,full_matrices=False)
    cov=(Vt.T*(1/s**2))@Vt
    if not np.isfinite(cov).all():
        return reject("invalid_uncertainty")
    report.update(status="accepted",reason=None,xyz=sol.x.tolist(),
        nominal_covariance_world2=cov.tolist(),nominal_std_world=np.sqrt(np.maximum(np.diag(cov),0)).tolist(),
        uncertainty_scope="local linearized independent given pixel sigma, exact cameras and correct point identity")
    return report


def residual_row(cam, point, observed_xy, control_jacobian, *, visibility,
                 confidence=1., image_normal=None):
    """Build a matched signed residual row for existing rest_handles solver.

    D P / Dctrl is 3×K in caller's units. For a point, use both pixel axes.
    For an explicitly corresponding traced rail station, use image_normal
    (sign is caller's observed oriented normal), so tangent displacement is
    not penalized. delta = target - current projection, the existing fitter's
    sign convention. Occluded/unknown/ambiguous rows return None, never zero.
    Recompute actual projection/visibility after any edit.
    """
    if visibility not in _VISIBILITY:
        raise ValueError("explicit visibility state required")
    if visibility!=VISIBLE:
        return None
    q=_real(observed_xy,"observed xy",(2,))
    _,_,_,_,_,(h,w)=_camera(cam)
    if not (0<=q[0]<w and 0<=q[1]<h):
        raise ValueError("visible observation outside camera raster")
    x=_real(point,"world point",(3,))
    D=_real(control_jacobian,"control derivative")
    if D.ndim!=2 or D.shape[0]!=3 or D.shape[1]<1:
        raise ValueError("need physical 3×K control derivative")
    c=_scalar(confidence,"confidence",0,strict=True)
    if c>1:
        raise ValueError("confidence must be in (0,1]")
    p,J,_=projection_jacobian(cam,x)
    d=q-p;J=J@D
    if image_normal is not None:
        n=_real(image_normal,"image normal",(2,))
        ln=np.linalg.norm(n)
        if not np.isfinite(ln) or ln==0:
            raise ValueError("expected nonzero image-space direction")
        n=n/ln
        d=np.array([n@d]);J=n[None]@J
    if not np.isfinite(J).all() or not np.isfinite(d).all():
        raise ValueError("unresolved residual row")
    return {"jacobian":J,"delta":d,"confidence":c}
