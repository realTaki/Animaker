"""Fit one rest-space displacement per semantic mesh handle, never per camera.

A view supplies its already-registered 2x3 physical projection Jacobian and
matched 2D displacement, in the same image coordinates. Occluded or ambiguous
handles must be omitted by the caller, not replaced by zero. Regularization is
explicitly in inverse rest units; max_displacement bounds each physical axis
relative to the captured input cage, not the vector norm. max_condition limits
the confidence-weighted unregularized projection Jacobian's singular ratio.
"""
import numpy as np
from scipy.optimize import least_squares


def fit_handle(views, *, max_displacement, ridge=0.0, pixel_transition=2.0, max_condition=1e3):
    if not len(views) or not np.isfinite([max_displacement,pixel_transition,ridge,max_condition]).all() or max_displacement<=0 or pixel_transition<=0 or ridge<0 or max_condition<1:
        raise ValueError("Expected calibrated observations, robust scale and positive bound")
    J=np.array([v['jacobian'] for v in views],dtype=float)
    target=np.array([v['delta'] for v in views],dtype=float)
    weight=np.array([v.get('confidence',1) for v in views],dtype=float)
    if J.shape!=(len(views),2,3) or target.shape!=(len(views),2) or not np.all(np.isfinite(J)) or not np.all(np.isfinite(target)) or weight.shape!=(len(views),) or not np.all((weight>0)&(weight<=1)):
        raise ValueError("Invalid calibrated handle observation")
    jt=(J*np.sqrt(weight)[:,None,None]).reshape(-1,3)
    # A mathematically nonzero third singular direction may still turn a
    # fraction of one pixel into unbounded depth. Uniform unit changes cancel.
    vals=np.linalg.svd(jt,compute_uv=False)
    if len(vals)<3 or vals[-1]<=np.finfo(float).eps*max(jt.shape)*vals[0] or vals[0]/vals[-1]>max_condition:
        raise ValueError("Insufficiently conditioned camera directions for a 3D handle")
    def residual(x):
        # Return both axes at their observed confidence. A softly saturating
        # loss avoids taking one stylized, drifting guide as true depth.
        return np.r_[(np.einsum('nai,i->na',J,x)-target).ravel()*np.repeat(np.sqrt(weight),2),np.sqrt(ridge)*x]
    m=least_squares(residual,np.zeros(3),bounds=(-max_displacement,max_displacement),loss='soft_l1',f_scale=pixel_transition)
    if not m.success or not np.all(np.isfinite(m.x)):raise ValueError('3D displacement solve did not converge')
    return m.x


def fit_handle_system(observations, *, lower, upper, regularizer=None,
                      pixel_transition=2.0, max_condition=1e3):
    """Fit K shared rest parameters from frozen, visible correspondences.

    Each observation supplies a finite real (1 or 2, K) projection Jacobian,
    a matching signed pixel delta, and a scalar confidence in (0, 1]. A 1D
    row may be a registered contour-normal or traced line displacement; a
    2D row may be a matched point. Zero/disallowed/occluded, ambiguous or
    held-out observations must be omitted by the caller. No camera fitting,
    automatic correspondence, shape synthesis, or visibility inference.

    lower/upper are finite K-vectors (in each control's explicit rest units)
    that bracket zero. Optional regularizer is an M×K linear matrix mapping
    displacement to dimensionless residuals (e.g. ridge/edge differences).
    Confidence weights the data residuals by sqrt(confidence). All residual
    rows, including the regularizer, use the same soft-L1 loss. A rank/condition
    check on the weighted *data alone* rejects unobservable controls: priors
    must not manufacture observations. If parameters have very different
    unit scales, use an explicit shared numerical parameterization beforehand.
    Returned K-vector is one bounded edit of the fixed cage, not a claim of
    visibility or validity of the moved geometry. Recompute true projection,
    silhouette, self/part crossings and held-out views on the exported asset.
    """
    # Convert only real numeric array entries. Reject complex, booleans, object
    # and coercible text, rather than changing a caller's data silently.
    def real_array(x, label):
        try:
            a = np.asarray(x)
            if a.dtype.kind not in "fiu":
                raise ValueError(f"{label} must be real numeric")
            a = a.astype(float)
            if not np.isfinite(a).all():
                raise ValueError(f"{label} must be finite")
            return a
        except (TypeError, OverflowError) as exc:
            raise ValueError(f"Invalid {label}") from exc
    s = real_array(pixel_transition, "pixel_transition")
    condition_limit = real_array(max_condition, "max_condition")
    lo, hi = real_array(lower, "lower"), real_array(upper, "upper")
    if (s.ndim or condition_limit.ndim or s <= 0 or condition_limit < 1 or
            lo.ndim != 1 or hi.shape != lo.shape or not len(lo) or
            np.any(lo >= hi) or np.any(lo > 0) or np.any(hi < 0)):
        raise ValueError("Expected finite positive robust scale, condition limit and edit bounds bracketing zero")
    k = len(lo)
    reg = np.empty((0,k)) if regularizer is None else real_array(regularizer, "regularizer")
    if reg.ndim != 2 or reg.shape[1] != k:
        raise ValueError("Regularizer must have K columns")
    if not isinstance(observations,(list,tuple)) or not len(observations):
        raise ValueError("Expected explicit nonempty registered observations")
    A, b = [], []
    for ob in observations:
        if not isinstance(ob,dict) or "jacobian" not in ob or "delta" not in ob:
            raise ValueError("Invalid registered observation")
        j = real_array(ob["jacobian"], "jacobian")
        d = real_array(ob["delta"], "delta")
        w = real_array(ob.get("confidence",1.), "confidence")
        if (j.ndim != 2 or j.shape[0] not in (1,2) or j.shape[1] != k or
                d.shape != (len(j),) or w.ndim or w <= 0 or w > 1):
            raise ValueError("Invalid observation dimensions or confidence")
        A.append(j*np.sqrt(w)); b.append(d*np.sqrt(w))
    A, b = np.vstack(A), np.concatenate(b)
    vals = np.linalg.svd(A,compute_uv=False)
    if (len(vals) < k or not np.isfinite(vals).all() or
            vals[-1] <= np.finfo(float).eps * max(A.shape) * vals[0] or
            vals[0]/vals[-1] > condition_limit):
        raise ValueError("Insufficiently conditioned camera data for shared handles")
    def residual(x):
        return np.r_[A@x-b, reg@x]
    # jac is exact for the caller's frozen local linearization; the optimizer
    # applies the robust loss to these data rows. The caller re-observes any
    # non-linear active silhouette/camera surface after a bounded edit.
    jac = np.vstack([A,reg])
    result = least_squares(residual,np.zeros(k),jac=lambda x:jac.copy(),
                           bounds=(lo,hi),loss="soft_l1",f_scale=float(s))
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError("Shared rest solve did not converge")
    return result.x
