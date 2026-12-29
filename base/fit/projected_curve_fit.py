"""Fit one editable visible quadratic guide with registered Camera observations.

Caller certifies feature identity, ordered visible path and endpoint controls.
Projection residuals compare geometric paths, not homologous interior samples.
No camera fit, image matching, hidden root inference, sheet or collision solver.
"""
from numbers import Integral, Real
import numpy as np
from scipy.optimize import least_squares
from base.fit.calibrated_measurements import projection_jacobian, pixel_ray, VISIBLE

VISIBILITY = {VISIBLE, "occluded", "ambiguous", "unknown", "out_of_view"}


def _finite(x, name, shape=None):
    a = np.asarray(x)
    if a.dtype.kind not in "fiu":
        raise ValueError(f"{name} must contain real numbers")
    a = a.astype(float)
    if (shape is not None and a.shape != shape) or not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite, expected shape {shape}")
    return a


def _positive(x, name, zero=False):
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, Real) or not np.isfinite(x) or x < 0 or (x == 0 and not zero):
        raise ValueError(f"{name} must be {'nonnegative' if zero else 'positive'} finite")
    return float(x)


def _count(x, name, lo, hi):
    if not isinstance(x, Integral) or isinstance(x, (bool, np.bool_)) or not lo <= x <= hi:
        raise ValueError(f"{name} must be an integer in {lo}..{hi}")
    return int(x)


def quadratic_bezier(controls, t):
    """P0, P1, P2 in metres; scalar or 1-D t in [0,1], returns N×3 or xyz."""
    c = _finite(controls, "quadratic controls", (3, 3))
    x = _finite(t, "quadratic parameter")
    if x.ndim > 1 or np.any((x < 0) | (x > 1)):
        raise ValueError("quadratic parameter must be scalar or vector in [0,1]")
    x = x[..., None]
    return (1-x)**2*c[0] + 2*x*(1-x)*c[1] + x**2*c[2]


def _arclength(points, n):
    # Uniform projected arclength is only a residual weighting rule.
    a = np.asarray(points, float)
    ds = np.r_[0, np.cumsum(np.linalg.norm(np.diff(a, axis=0), axis=1))]
    keep = np.r_[True, np.diff(ds) > 1e-10]
    a, ds = a[keep], ds[keep]
    if ds[-1] < 1e-8:
        raise ValueError("collapsed projected or observed guide")
    return np.stack([np.interp(np.linspace(0, ds[-1], n), ds, a[:, k])
                     for k in range(a.shape[1])], axis=1)


def _distance_segments(points, poly):
    a, w = poly[:-1], poly[1:]-poly[:-1]
    l = np.sum(w*w, axis=1)
    keep = l > 1e-12
    a, w, l = a[keep], w[keep], l[keep]
    if not len(l):
        raise ValueError("polyline has no nonzero segment")
    dif = points[:, None] - a[None]
    u = np.clip(np.einsum("nki,ki->nk", dif, w)/l, 0, 1)
    return np.linalg.norm(dif-u[:, :, None]*w[None], axis=2).min(axis=1)


def _endpoint(endpoint, name):
    """Existing triangulate_track receipt or explicitly conditional 3D control."""
    if not isinstance(endpoint, dict) or not isinstance(endpoint.get("status"), str):
        raise ValueError(f"{name} requires explicit endpoint status")
    scope = endpoint.get("uncertainty_scope")
    out = {"status": endpoint["status"], "uncertainty_scope": scope,
           "reason": endpoint.get("reason")}
    if endpoint["status"] not in {"accepted", "conditional_control"}:
        return None, out
    if not isinstance(scope, str) or not scope.strip():
        raise ValueError(f"{name} needs uncertainty_scope, even if unknown")
    xyz = _finite(endpoint.get("xyz"), name, (3,))
    out["xyz"] = xyz.tolist()
    if "nominal_std_world" in endpoint:
        std = _finite(endpoint["nominal_std_world"], "endpoint std", (3,))
        if np.any(std < 0):
            raise ValueError("endpoint standard deviation must be nonnegative")
        out["nominal_std_world"] = std.tolist()
    return xyz, out


def fit_projected_quadratic(
        views, start, end, *, control_offset_limit_m,
        min_train_views=3, min_held_views=1, min_ray_angle_deg=20.,
        endpoint_max_px=8., max_data_condition=50.,
        max_held_rms_px=5., max_held_p95_px=8., min_held_relative_gain=.10,
        arc_samples=40, curve_samples=65, max_nfev=120):
    """Fit only P1, preserving fixed independently qualified P0 and P2.

    Each view is {view_id, role:'train'|'held', visibility, camera, polyline_px,
    sigma_px?(optional measurement metadata)}. Ordered pixel-edge coordinates
    Nx2, same semantic start→terminal path. Excluded visibility rows may omit
    camera/points; ignored. At least the explicit number of *visible* train
    and held views is required. Only train rows enter optimization. Report
    equal-view symmetric distance from arclength samples to the *other
    polyline segments*, not shared physical parameter correspondences.

    Endpoints: pass an accepted calibrated_measurements.triangulate_track
    receipt, or {status:'conditional_control',xyz,uncertainty_scope}. Rejected
    endpoint => no fit. Optional sigma_px is disclosed, not used to weight
    views; this measured recipe uses equal view and direction weighting.
    The bounded box for P1 is relative to the endpoint midpoint (metres);
    this is an explicit representation prior, not confidence.

    Accepted output contains controls_world_m [P0,P1,P2]. Rejected output
    omits usable controls; a post-fit diagnostic_candidate_controls_world_m
    can preserve a failed candidate. Straight comparator uses exactly the
    same two endpoint controls. Conditioning is data Jacobian in metre
    parameters, not a confidence interval (arc residuals are correlated).
    """
    limit = _positive(control_offset_limit_m, "control offset limit")
    min_train_views = _count(min_train_views, "min train views", 2, 128)
    min_held_views = _count(min_held_views, "min held views", 1, 128)
    arc_samples = _count(arc_samples, "arclength samples", 2, 256)
    curve_samples = _count(curve_samples, "curve samples", 3, 512)
    max_nfev = _count(max_nfev, "max evaluations", 1, 1000)
    angle_gate = _positive(min_ray_angle_deg, "minimum ray angle")
    cond_gate = _positive(max_data_condition, "maximum data condition")
    ep_gate = _positive(endpoint_max_px, "endpoint max error")
    rms_gate = _positive(max_held_rms_px, "maximum held RMS")
    p95_gate = _positive(max_held_p95_px, "maximum held p95")
    gain_gate = _positive(min_held_relative_gain, "minimum held gain", zero=True)
    if angle_gate > 90 or cond_gate < 1 or gain_gate >= 1:
        raise ValueError("angle≤90, condition≥1, gain<1 required")
    a, a_meta = _endpoint(start, "start")
    c, c_meta = _endpoint(end, "end")
    report = {"status": "rejected", "reason": None, "rows": [],
              "endpoint_start": a_meta, "endpoint_end": c_meta,
              "uncertainty_scope": (
                  "Conditional on caller-certified visibility, feature identity, ordered paths, "
                  "camera and endpoint controls. Equal arc-sample/view weights; optional sigma only "
                  "metadata. Jacobian conditioning and observed held errors are not statistical "
                  "covariance or a hidden-surface guarantee."),
              "gates_requested": {"min_train_views": min_train_views, "min_held_views": min_held_views,
                                  "min_ray_angle_deg": angle_gate, "endpoint_max_px": ep_gate,
                                  "max_data_condition": cond_gate, "max_held_rms_px": rms_gate,
                                  "max_held_p95_px": p95_gate, "min_held_relative_gain": gain_gate}}
    def reject(reason):
        report["reason"] = reason
        return report
    if a is None or c is None:
        return reject("unqualified_endpoint")
    if np.linalg.norm(a-c) < .001:
        return reject("collapsed_endpoints")
    if not isinstance(views, (list, tuple)) or not 1 <= len(views) <= 128:
        raise ValueError("explicit nonempty bounded view roster required")
    used, seen = [], set()
    for ob in views:
        if not isinstance(ob, dict) or not isinstance(ob.get("view_id"), str) or not ob["view_id"] or ob["view_id"] in seen:
            raise ValueError("unique nonempty view_id required")
        seen.add(ob["view_id"])
        role, vis = ob.get("role"), ob.get("visibility")
        if not isinstance(role, str) or not isinstance(vis, str) or role not in {"train", "held"} or vis not in VISIBILITY:
            raise ValueError("each view requires explicit role and visibility")
        row = {"view_id": ob["view_id"], "role": role, "visibility": vis}
        report["rows"].append(row)
        if vis != VISIBLE:
            continue
        cam = ob.get("camera")
        if cam is None:
            raise ValueError("visible view requires Camera")
        poly = _finite(ob.get("polyline_px"), "observed polyline")
        if poly.ndim != 2 or poly.shape[1] != 2 or not 2 <= len(poly) <= 4096:
            raise ValueError("visible polyline must contain 2..4096 xy coordinates")
        if np.linalg.norm(np.diff(poly, axis=0), axis=1).sum() < 1e-8:
            raise ValueError("collapsed visible polyline")
        if ob.get("sigma_px") is not None:
            row["sigma_px"] = _positive(ob["sigma_px"], "polyline sigma")
        else:
            row["sigma_px"] = None
        # Check existing Camera and observed raster geometry, without inferring visibility.
        pp, _, _ = projection_jacobian(cam, np.stack([a, c]))
        h, w = cam.size
        if np.any(poly < 0) or np.any(poly >= [w, h]):
            raise ValueError("visible polyline lies outside source raster")
        if role == "train":
            row["endpoint_errors_px"] = np.linalg.norm(pp-poly[[0, -1]], axis=1).tolist()
        used.append((row, cam, poly))
    fit = [x for x in used if x[0]["role"] == "train"]
    held = [x for x in used if x[0]["role"] == "held"]
    report.update(train_visible_count=len(fit), held_visible_count=len(held))
    if len(fit) < min_train_views or len(held) < min_held_views:
        return reject("insufficient_visible_views")
    if any(max(row["endpoint_errors_px"]) > ep_gate for row, _, _ in fit):
        return reject("train_endpoint_semantic_gate")
    midpoint = (a+c)/2
    # Ray directions at the midpoint are an explicit geometry observability check.
    rays = []
    for _, cam, _ in fit:
        pixel, _, _ = projection_jacobian(cam, midpoint)
        _, direction = pixel_ray(cam, pixel)
        rays.append(direction)
    rays = np.asarray(rays)
    acute = np.degrees(np.arccos(np.clip(np.abs(rays@rays.T), 0, 1)))
    np.fill_diagonal(acute, 0)
    report["max_acute_ray_angle_deg"] = float(acute.max())
    if report["max_acute_ray_angle_deg"] < angle_gate:
        return reject("ray_geometry_unobservable")
    t = np.linspace(0, 1, curve_samples)
    def residual(b, roster):
        x = quadratic_bezier(np.stack([a, b, c]), t)
        residuals = []
        for _, cam, source in roster:
            q = projection_jacobian(cam, x)[0]
            sr, qr = _arclength(source, arc_samples), _arclength(q, arc_samples)
            residuals.extend(np.r_[_distance_segments(qr, source), _distance_segments(sr, q)])
        return np.asarray(residuals)
    try:
        sol = least_squares(lambda b: residual(b, fit), midpoint,
                            bounds=(midpoint-limit, midpoint+limit),
                            diff_step=1e-5, x_scale=.01, max_nfev=max_nfev)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        return reject("projection_or_refinement_invalid")
    if not np.isfinite(sol.x).all() or not np.isfinite(sol.jac).all():
        return reject("nonfinite_refinement")
    controls = np.stack([a, sol.x, c])
    report["diagnostic_candidate_controls_world_m"] = controls.tolist()
    singular = np.linalg.svd(sol.jac, compute_uv=False)
    rank = int(np.linalg.matrix_rank(sol.jac))
    cond = float(singular[0]/singular[-1]) if rank == 3 and singular[-1] > 0 else None
    if cond is not None and not np.isfinite(cond):
        cond = None
    report.update(solver_success=bool(sol.success), nfev=int(sol.nfev), data_rank=rank,
                  data_condition=cond, data_singular_values=singular.tolist(),
                  control_offset_from_midpoint_m=(sol.x-midpoint).tolist(),
                  bound_hits=(np.abs(sol.x-midpoint) >= limit-min(1e-6, limit*.01)).tolist(),
                  curve_length_m=float(np.linalg.norm(np.diff(quadratic_bezier(controls,t),axis=0),axis=1).sum()),
                  endpoint_distance_m=float(np.linalg.norm(a-c)))
    def score(b, entry):
        q = residual(b, [entry])
        return {"rms_px": float(np.sqrt(np.mean(q*q))),
                "p95_px": float(np.percentile(q,95)), "max_px": float(q.max())}
    try:
        for x in used:
            if x[0]["role"] == "held":
                pp, _, _ = projection_jacobian(x[1], np.stack([a,c]))
                x[0]["endpoint_errors_px"] = np.linalg.norm(pp-x[2][[0,-1]],axis=1).tolist()
            x[0]["straight"] = score(midpoint, x)
            x[0]["quadratic"] = score(sol.x, x)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        return reject("evaluation_projection_invalid")
    base = float(np.mean([q[0]["straight"]["rms_px"] for q in held]))
    better = float(np.mean([q[0]["quadratic"]["rms_px"] for q in held]))
    gain = 1-better/base if base > 1e-12 else None
    held_rms = max(q[0]["quadratic"]["rms_px"] for q in held)
    held_p95 = max(q[0]["quadratic"]["p95_px"] for q in held)
    report.update(mean_held_straight_rms_px=base, mean_held_curve_rms_px=better,
                  held_mean_rms_relative_gain=gain,
                  held_rms_max_px=held_rms,held_p95_max_px=held_p95)
    if not sol.success:
        return reject("refinement_failed")
    if rank != 3 or cond is None or cond > cond_gate:
        return reject("control_unobservable")
    if any(max(q[0]["endpoint_errors_px"]) > ep_gate for q in held):
        return reject("held_endpoint_semantic_gate")
    if held_rms > rms_gate or held_p95 > p95_gate:
        return reject("held_projection_gate")
    if gain is None or gain < gain_gate:
        return reject("straight_comparator_not_improved")
    report.update(status="accepted", reason=None, controls_world_m=controls.tolist())
    report.pop("diagnostic_candidate_controls_world_m")
    return report
