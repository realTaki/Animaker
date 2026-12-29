"""Explicit finite-state qualification and exact class sum for native 4/8-slot weights.

Q9/e38 supports this on a fixed, genuine native transform roster only. This
module neither infers hierarchy/semantics nor asserts equivalence between
unsampled times or with different matrices, binds, animation or IK.
"""
from dataclasses import dataclass
import numpy as np


def require(ok, message):
    if not ok:raise ValueError(message)


@dataclass(frozen=True)
class Equivalence:
    representatives: tuple
    support: tuple
    states: int
    max_abs_difference: float
    tolerance: float


def qualify_equivalence(matrices, representatives, positive_support, tolerance=1e-6):
    """Qualify explicit joint idempotent representatives for supplied actual states.

    Input matrices are skin world * original inverse bind, row-major affine.
    positive_support lists precisely the joint IDs for rows needing reduction.
    The frozen receipt is scoped to these supplied native states and binds.
    """
    M=np.asarray(matrices);r=np.asarray(representatives);sup=np.asarray(positive_support)
    require(M.ndim==4 and M.shape[2:]==(4,4) and min(M.shape[:2])>0 and M.dtype.kind=='f' and np.isfinite(M).all(),'Invalid finite native matrix roster')
    require(np.max(abs(M[:,:,3,:]-[0,0,0,1]))<=1e-6,'Nonaffine skin transform')
    n=M.shape[1]
    require(r.shape==(n,) and r.dtype.kind in 'iu' and np.all((r>=0)&(r<n)),'Invalid explicit representative mapping')
    require(np.array_equal(r[r],r),'Representative mapping must be idempotent')
    require(sup.ndim==1 and len(sup)>0 and sup.dtype.kind in 'iu' and len(set(sup.tolist()))==len(sup) and np.all((sup>=0)&(sup<n)),'Invalid positive-support IDs')
    require(np.isfinite(tolerance) and 0<tolerance<=1e-6,'Invalid qualified tolerance')
    # Native affine deformation must retain a non-singular linear transform
    # in the qualified participating domain.
    ids=np.unique(np.r_[sup,r[sup]])
    require(np.all(abs(np.linalg.det(M[:,ids,:3,:3]))>1e-12),'Singular qualified transform')
    maximum=float(np.max(abs(M[:,sup]-M[:,r[sup]])))
    require(maximum<=tolerance,'Supplied skin transforms are not equivalent')
    return Equivalence(tuple(map(int,r)),tuple(sorted(map(int,sup))),len(M),maximum,float(tolerance))


def sum_equivalent_weights(joints, weights, matrices, representatives, positive_support, tolerance=1e-6):
    """Return four explicit slots; untouched first-four bytes preserved.

    Stored Float32 source weights, Float64 accumulation and final Float32
    rounding match the actual Q9/e38 native reader. For >4
    positive native slots, sum *all* weights by qualified class, then sort by
    descending weight, ascending joint ID; no lossy strongest-four fallback.
    Rows with <=4 must already occupy first four slots, else refuse rather than
    move protected slots. A new native pose/physical evaluation remains needed.
    """
    # Always recheck the supplied transform roster, never trust a caller-made
    # token or an old receipt after motion/bind changes.
    qualified=qualify_equivalence(matrices,representatives,positive_support,tolerance)
    J=np.asarray(joints);W=np.asarray(weights);n=len(qualified.representatives)
    require(J.ndim==2 and J.shape==W.shape and J.shape[1] in (4,8) and len(J)>0 and J.dtype.kind=='u' and W.dtype==np.float32,'Invalid aligned unsigned J / Float32 W')
    require(np.all(J<n) and np.isfinite(W).all() and np.all(W>=0) and np.all(abs(W.sum(1)-1)<=1e-5),'Invalid native joint indices or weights')
    r=np.asarray(qualified.representatives,dtype=np.int64);support=set(qualified.support)
    require(len(r)<=np.iinfo(J.dtype).max+1,'Joint domain exceeds slot capacity')
    active=W>0;mask=active.sum(1)>4
    require(not np.any(active[~mask,4:]),'Positive protected row outside first four slots')
    require(set(J[mask][active[mask]].tolist())<=support,'Unqualified joint in affected row')
    j0=J[:,:4].copy();w0=W[:,:4].copy()
    native=W.astype(np.float64)
    norm=native/native.sum(1,keepdims=True)
    for row in np.flatnonzero(mask):
        ids=J[row][active[row]];ws=norm[row][active[row]];group=r[ids];uq=np.unique(group)
        require(len(uq)<=4,'More than four qualified classes: no lossy fallback')
        v=np.array([ws[group==j].sum()for j in uq]);order=np.lexsort((uq,-v));jj=uq[order];ww=v[order]/v.sum()
        j0[row]=0;w0[row]=0.;j0[row,:len(jj)]=jj;w0[row,:len(jj)]=ww
    require(np.isfinite(w0).all() and np.all(w0>=0) and np.all(abs(w0.sum(1)-1)<=1e-5),'Invalid summed result')
    return j0,w0,{'rows':len(J),'affectedRows':int(mask.sum()),'unaffectedRows':int((~mask).sum()),
                  'qualifiedStateCount':qualified.states,'maxMatrixDifference':qualified.max_abs_difference}
