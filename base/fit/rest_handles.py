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
