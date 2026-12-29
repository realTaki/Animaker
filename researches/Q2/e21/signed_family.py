"""Post-freeze reusable numerical primitives from Q2/e21.
Pure functions: no renderer, source-specific masks, truth, optimizer or files.
Signed family branch 0 is positive, branch 1 is negative.
The fit uses additive native deltas, not an inferred anatomical surface.
"""
import numpy as np

def _real_array(a, name):
    a = np.asarray(a)
    if a.dtype.kind not in "iuf" or not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be finite, real, nonboolean")
    return a.astype(float, copy=False)

def evaluate_signed_families(base, paired_deltas, coefficients):
    """Evaluate P + sum(max(w,0)*D+) + sum(max(-w,0)*D-).
    base is (N,3), paired_deltas (K,2,N,3), coefficients (K,) in [-1,1].
    The source must supply compatible, same-vertex positive and negative deltas.
    No opposite pair co-activation, no guarantee of cross-family compatibility.
    """
    p = _real_array(base, "base")
    d = _real_array(paired_deltas, "paired_deltas")
    w = _real_array(coefficients, "coefficients")
    if p.ndim != 2 or p.shape[1] != 3 or len(p) == 0:
        raise ValueError("base must be nonempty N×3")
    if w.ndim != 1 or not len(w) or d.shape != (len(w),2,*p.shape):
        raise ValueError("paired_deltas and coefficient shapes do not match base")
    if np.any(np.abs(w)>1):
        raise ValueError("signed coefficients must be in [-1,1]")
    result = p+np.einsum("k,kij->ij",np.maximum(w,0),d[:,0])+np.einsum("k,kij->ij",np.maximum(-w,0),d[:,1])
    if not np.all(np.isfinite(result)):
        raise ValueError("nonfinite evaluated coordinates")
    return result

def grouped_measurement_residual(measured, target, groups, *, invalid=False, missing_penalty=20.):
    """Concatenate pixel residuals, normalizing each fixed group by sqrt(size).
    Groups must be explicitly fixed nonempty sequences of distinct qualified keys.
    Absent/nonfinite target rows are an input error; a missing candidate row must
    be *explicitly* None and incurs the fixed positive penalty. If a whole
    candidate measurement is invalid, apply that penalty to every active row.
    No silent dropping of previously qualified observations.
    """
    gs=[tuple(g) for g in groups]
    keys=[k for g in gs for k in g]
    if not gs or any(not g for g in gs) or len(set(keys))!=len(keys):
        raise ValueError("groups must be nonempty and have distinct keys")
    if not isinstance(invalid,(bool,np.bool_)):
        raise ValueError("invalid must be boolean")
    penalty=_real_array(missing_penalty,"missing_penalty")
    if penalty.ndim or penalty<=0:
        raise ValueError("missing_penalty must be positive scalar")
    if any(k not in target or target[k] is None or k not in measured for k in keys):
        raise ValueError("require all fixed keys in target and measured records")
    goal=_real_array([target[k] for k in keys],"target")
    if goal.shape!=(len(keys),):
        raise ValueError("target rows must be scalars")
    vals=[target[k]+float(penalty) if invalid or measured[k] is None else measured[k] for k in keys]
    vals=_real_array(vals,"measurements")
    if vals.shape!=goal.shape:
        raise ValueError("measurements must be scalars")
    scale=np.concatenate([np.full(len(g),1/np.sqrt(len(g))) for g in gs])
    return (vals-goal)*scale
