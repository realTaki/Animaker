"""Editable star-shaped radial connection between actual native end rims.

Local frame: X width, Y increasing along axis, Z depth; supplied points,
outward geometric normals, common XZ origin and units. This is a continuous
profile and sampling operator, not an image fitter, skeleton or seam gate.
"""
from dataclasses import dataclass
import numpy as np


def _points(x, name, d=3):
    raw=np.asarray(x)
    if raw.dtype.kind not in "iuf":raise ValueError(f"{name}: real numeric coefficients required")
    a=raw.astype(float)
    if a.ndim != 2 or a.shape[1] != d or not len(a) or not np.isfinite(a).all():
        raise ValueError(f"{name}: expected finite Nx{d} array")
    return a


def _vec(x, name, count=None):
    raw=np.asarray(x)
    if raw.dtype.kind not in "iuf":raise ValueError(f"{name}: real numeric coefficients required")
    a=raw.astype(float)
    if a.ndim != 1 or not len(a) or (count is not None and len(a) != count) or not np.isfinite(a).all():
        raise ValueError(f"{name}: expected finite vector")
    return a


def _positive(x, name, allow_zero=False):
    if not np.isscalar(x) or isinstance(x, (bool, np.bool_)) or not np.isfinite(x) or x < 0 or (x == 0 and not allow_zero):
        raise ValueError(f"{name}: expected finite {'nonnegative' if allow_zero else 'positive'} number")
    return float(x)


def _unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    if not np.isfinite(n).all() or np.any(n <= 0):
        raise ValueError("undefined zero/nonfinite direction")
    return v/n


def _cross2(a, b):
    return a[...,0]*b[...,1]-a[...,1]*b[...,0]


def _phases(u, ordered=False):
    a = _vec(u, "phase")
    if np.any(a < 0) or np.any(a >= 1):
        raise ValueError("phase must be in [0,1); do not duplicate the 1 endpoint")
    if ordered and (len(a) < 3 or np.any(np.diff(a) <= 0) or np.max(np.diff(np.r_[a,a[0]+1])) >= .5):
        raise ValueError("expected ordered strictly increasing star-shaped cycle, each angular gap < half a turn")
    return a


def _times(t):
    a = _vec(np.atleast_1d(t), "t")
    if np.any((a < 0)|(a > 1)):
        raise ValueError("t must lie in [0,1]")
    return a


@dataclass(frozen=True)
class RaySamples:
    points: np.ndarray
    radius: np.ndarray
    direction_xz: np.ndarray
    values: np.ndarray | None


class PolarRing:
    """One actual ordered cycle, with only a cyclic rotation to common phase.

    Do not pass a repeated closing vertex or independently sort unordered
    coordinates. Reverse a qualified opposite cycle explicitly at the caller.
    Numerical evaluation follows real straight native edges; raw endpoint
    points/attributes remain authoritative.
    """
    def __init__(self, points, normals, origin_xz):
        p = _points(points, "ring points")
        n = _points(normals, "ring geometric normals")
        if len(p) < 3 or n.shape != p.shape or len(np.unique(p,axis=0)) != len(p):
            raise ValueError("ring must have matching unique points and normals")
        _unit(n)
        o = _vec(origin_xz, "common origin XZ",2)
        q = p[:,[0,2]]-o
        if np.any(np.linalg.norm(q,axis=1) <= 0):
            raise ValueError("ring touches polar origin")
        u = np.mod(np.arctan2(q[:,0],q[:,1])+np.pi,2*np.pi)/(2*np.pi)
        order = np.roll(np.arange(len(u)),-int(np.argmin(u)))
        self.phase = _phases(u[order],ordered=True)
        self.origin = o.copy()
        self.order = order
        self.points = p[order].copy()
        self.normals = n[order].copy()

    def _sample_sorted(self, s, values=None):
        s = _phases(s)
        p,u,o = self.points,self.phase,self.origin
        ss = np.where(s<u[0],s+1,s)
        U = np.r_[u,u[0]+1]
        ind = np.clip(np.searchsorted(U,ss,side="right")-1,0,len(u)-1)
        k = (ind+1)%len(u)
        a = p[ind][:,[0,2]]-o
        b = p[k][:,[0,2]]-o
        th = 2*np.pi*s-np.pi
        d = np.stack([np.sin(th),np.cos(th)],1)
        den = _cross2(b-a,d)
        if np.any(abs(den) <= 0):
            raise ValueError("radial intersection parallel with native rim edge")
        f = -_cross2(a,d)/den
        if not np.isfinite(f).all() or np.min(f)<-1e-8 or np.max(f)>1+1e-8:
            raise ValueError("rim does not provide the declared positive single ray intersection")
        q = p[ind]+f[:,None]*(p[k]-p[ind])
        r = ((q[:,[0,2]]-o)*d).sum(1)
        if r.min()<=0 or np.max(abs(_cross2(q[:,[0,2]]-o,d)))>1e-8*max(1.,r.max()):
            raise ValueError("invalid radial intersection")
        v = None
        if values is not None:
            a = np.asarray(values)
            if a.ndim!=2 or a.shape[0]!=len(p) or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
                raise ValueError("values: one finite numeric vector per native vertex")
            a=a.astype(float)
            v = a[ind]+f[:,None]*(a[k]-a[ind])
        return RaySamples(q,r,d,v)

    def sample(self, phases, values=None):
        """Query phases and optionally interpolate continuous numeric values.
        Values use the original input order (not reordered ring.points).
        Joint IDs are categorical, not continuous values.
        """
        if values is not None:
            v=np.asarray(values)
            if v.ndim!=2 or len(v)!=len(self.order):raise ValueError("one value row per original ring point")
            values=v[self.order]
        return self._sample_sorted(phases,values)


class RadialHermiteProfile:
    """Per-phase axial Hermite interpolation through both measured true rims.

    dr/dY=-nY/(nXZ·ray), preserving an actual outward tangent plane on
    each native end in this radial chart. Native rim Y need not be planar.
    Fixed common XZ origin, but measured asymmetric shape and section
    bounding-box center can change with t.
    """
    def __init__(self, lower, upper, *, min_radius, min_radial_normal_dot,
                 max_abs_radial_slope, min_axial_span=0.):
        if not isinstance(lower,PolarRing) or not isinstance(upper,PolarRing) or not np.array_equal(lower.origin,upper.origin):
            raise ValueError("need two qualified PolarRing inputs with same origin and gauge")
        self.lower,self.upper=lower,upper
        self.origin=lower.origin.copy()
        self.min_radius=_positive(min_radius,"min_radius",True)
        self.min_radial_normal_dot=_positive(min_radial_normal_dot,"min_radial_normal_dot")
        if self.min_radial_normal_dot>=1:raise ValueError("radial normal dot minimum must be <1")
        self.max_abs_radial_slope=_positive(max_abs_radial_slope,"max_abs_radial_slope")
        self.min_axial_span=_positive(min_axial_span,"min_axial_span",True)
        self.native_phase=np.unique(np.r_[lower.phase,upper.phase])
        self.support=np.unique(np.r_[self.native_phase,np.mod((self.native_phase+np.r_[self.native_phase[1:],self.native_phase[0]+1])/2,1)])
        self.parameters(self.support)

    def parameters(self, phases):
        a=self.lower._sample_sorted(phases,self.lower.normals)
        b=self.upper._sample_sorted(phases,self.upper.normals)
        na,nb=_unit(a.values),_unit(b.values);d=a.direction_xz
        den0=(na[:,[0,2]]*d).sum(1);den1=(nb[:,[0,2]]*d).sum(1)
        if min(den0.min(),den1.min())<=self.min_radial_normal_dot:
            raise ValueError("native rim tangent not sufficiently radial; split chart or choose another boundary")
        dr0=-na[:,1]/den0;dr1=-nb[:,1]/den1
        if max(abs(dr0).max(),abs(dr1).max())>=self.max_abs_radial_slope:
            raise ValueError("native rim radial slope exceeds declared bound")
        dy=b.points[:,1]-a.points[:,1]
        if dy.min()<=self.min_axial_span or min(a.radius.min(),b.radius.min())<=self.min_radius:
            raise ValueError("rim ordering, span or radius invalid for this profile")
        # Guard analytic interior minima on each queried meridian, not only t samples.
        # r(t)=c3*t^3+c2*t^2+c1*t+r0; its derivative is quadratic.
        r0,r1=a.radius,b.radius;c1=dy*dr0;c2=-3*r0-2*c1+3*r1-dy*dr1;c3=2*r0+c1-2*r1+dy*dr1
        aa=3*c3;bb=2*c2;cc=c1
        scale=np.maximum.reduce((abs(aa),abs(bb),abs(cc),np.full_like(aa,1e-300)))
        linear=abs(aa)<=np.finfo(float).eps*scale
        disc=bb*bb-4*aa*cc
        qq=-.5*(bb+np.copysign(np.sqrt(np.maximum(disc,0)),bb))
        roots=[np.divide(-cc,bb,out=np.full_like(cc,np.nan),where=linear&(bb!=0)),
               np.divide(qq,aa,out=np.full_like(cc,np.nan),where=~linear&(disc>=0)),
               np.divide(cc,qq,out=np.full_like(cc,np.nan),where=~linear&(disc>=0)&(qq!=0))]
        for t in roots:
            valid=np.isfinite(t)&(t>0)&(t<1)
            if np.any((((c3[valid]*t[valid]+c2[valid])*t[valid]+c1[valid])*t[valid]+r0[valid])<=self.min_radius):
                raise ValueError("radial cubic crosses the declared minimum between endpoints")
        return a.points,b.points,a.radius,b.radius,d,dy,dr0,dr1

    def evaluate(self, phases,t,derivative=False,second=False):
        L,U,r0,r1,d,dy,m0,m1=self.parameters(phases)
        t=_times(t).reshape(-1,1)
        r=(2*t**3-3*t**2+1)*r0+(t**3-2*t**2+t)*dy*m0+(-2*t**3+3*t**2)*r1+(t**3-t**2)*dy*m1
        if not np.isfinite(r).all() or r.min()<=self.min_radius:
            raise ValueError("continuous profile radius invalid at queried support")
        p=np.empty((len(t),len(r0),3))
        p[:,:,[0,2]]=self.origin+r[:,:,None]*d
        p[:,:,1]=L[:,1]+t*dy
        if not derivative and not second:return p
        dr=(6*t**2-6*t)*r0+(3*t**2-4*t+1)*dy*m0+(-6*t**2+6*t)*r1+(3*t**2-2*t)*dy*m1
        dp=np.empty_like(p);dp[:,:,[0,2]]=dr[:,:,None]*d;dp[:,:,1]=dy
        if not second:return p,dp
        d2=(12*t-6)*r0+(6*t-4)*dy*m0+(-12*t+6)*r1+(6*t-2)*dy*m1
        ddp=np.zeros_like(p);ddp[:,:,[0,2]]=d2[:,:,None]*d
        return p,dp,ddp


@dataclass(frozen=True)
class RingPlan:
    t: np.ndarray
    phases: tuple
    support: np.ndarray
    intervals: tuple
    angular_chord_errors: np.ndarray


def adaptive_ring_plan(profile, *, max_arc,max_chord_error,max_turn_deg,
                       min_axial_gap,angular_chord_error=None,
                       interval_samples=9,max_depth=24):
    """Sample own analytic profile; limits checked on finite declared support.
    Exact endpoint phase rosters retained, no uniform-resampling of a seam.
    """
    max_arc=_positive(max_arc,"max_arc");err=_positive(max_chord_error,"max_chord_error")
    turn=_positive(max_turn_deg,"max_turn_deg");gap=_positive(min_axial_gap,"min_axial_gap")
    angular=err if angular_chord_error is None else _positive(angular_chord_error,"angular_chord_error")
    if not isinstance(interval_samples,int) or interval_samples<3 or not isinstance(max_depth,int) or max_depth<1 or max_depth>40:
        raise ValueError("invalid finite sample or subdivision budget")
    support=profile.support
    def interval(a,b):
        t=np.linspace(a,b,interval_samples);p,v=profile.evaluate(support,t,True);u=_unit(v)
        length=np.linalg.norm(np.diff(p,axis=0),axis=-1).sum(0)
        angle=np.degrees(np.arccos(np.clip(np.sum(u[1:]*u[:-1],axis=-1),-1,1))).sum(0)
        chord=p[0][None]+((t-a)/(b-a))[:,None,None]*(p[-1]-p[0])[None]
        e=np.linalg.norm(p-chord,axis=-1)
        return dict(a=float(a),b=float(b),min_axial_gap=float((p[-1,:,1]-p[0,:,1]).min()),
                    max_arc=float(length.max()),max_chord_error=float(e.max()),
                    max_tangent_turn_deg=float(angle.max()),
                    qualified=bool(length.max()<=max_arc and e.max()<=err and angle.max()<=turn))
    def refine(a,b,d):
        r=interval(a,b)
        if r["qualified"]:return [r]
        if d>=max_depth or r["min_axial_gap"]/2<gap:
            raise ValueError(f"longitudinal sampling infeasible under minimum gap/budget: {r}")
        m=(a+b)/2
        return refine(a,m,d+1)+refine(m,b,d+1)
    rows=refine(0.,1.,0);t=np.array([rows[0]["a"]]+[r["b"] for r in rows])
    def angles(t):
        if t==0:return profile.lower.phase.copy(),0.
        if t==1:return profile.upper.phase.copy(),0.
        u=(profile.lower.phase if t<=.5 else profile.upper.phase).copy()
        truth=profile.evaluate(support,t)[0]
        def errors(u):
            p=profile.evaluate(u,t)[0]
            ss=np.where(support<u[0],support+1,support);U=np.r_[u,u[0]+1]
            i=np.clip(np.searchsorted(U,ss,side="right")-1,0,len(u)-1);k=(i+1)%len(u)
            a,b=p[i],p[k];v=b-a;den=np.sum(v*v,axis=1)
            if np.any(den<=0):raise ValueError("collapsed angular chord")
            l=np.clip(np.sum((truth-a)*v,axis=1)/den,0,1)
            return np.linalg.norm(truth-(a+l[:,None]*v),axis=1)
        for _ in range(len(support)):
            e=errors(u);i=int(e.argmax())
            if e[i]<=angular:return u,float(e.max())
            if np.any(np.isclose(u,support[i],atol=1e-10,rtol=0)):
                raise ValueError("angular profile cannot meet declared sampled chord tolerance")
            u=np.sort(np.r_[u,support[i]])
        raise ValueError("angular refinement budget exhausted")
    rings,errors=zip(*(angles(float(x)) for x in t))
    return RingPlan(t,tuple(rings),support.copy(),tuple(rows),np.asarray(errors))


def phase_zipper(ua,ub,offset_a=0,offset_b=None):
    """Same declared monotone phase at both rings; no nearest rephasing.
    One triangle per edge event, ties advance lower ring first.
    Actual winding/outward/collision remains a separate geometry audit.
    """
    ua=_phases(ua,True);ub=_phases(ub,True)
    if offset_b is None:offset_b=offset_a+len(ua)
    if any(not isinstance(x,(int,np.integer))or x<0 for x in (offset_a,offset_b)):
        raise ValueError("nonnegative integer offsets required")
    a,b=len(ua),len(ub)
    if not (offset_a+a<=offset_b or offset_b+b<=offset_a):raise ValueError("ring vertex index ranges overlap")
    i=j=0;out=[]
    while i<a or j<b:
        ta=ua[0]+1 if i==a-1 else ua[i+1] if i<a-1 else 10.
        tb=ub[0]+1 if j==b-1 else ub[j+1] if j<b-1 else 10.
        if ta<=tb:out.append([offset_a+i%a,offset_a+(i+1)%a,offset_b+j%b]);i+=1
        else:out.append([offset_a+i%a,offset_b+(j+1)%b,offset_b+j%b]);j+=1
    if i!=a or j!=b:raise AssertionError("incomplete phase zipper")
    return np.asarray(out,dtype=np.int64)


def _plan(profile,plan):
    t=_times(plan.t);u=tuple(_phases(x,True) for x in plan.phases)
    if len(t)!=len(u) or t[0]!=0 or t[-1]!=1 or np.any(np.diff(t)<=0) or not np.array_equal(u[0],profile.lower.phase) or not np.array_equal(u[-1],profile.upper.phase):
        raise ValueError("plan must preserve both original phase rosters and monotone t")
    return t,u


def realize_profile(profile,plan,*,dtype=None):
    """Actual open-ended indexed bridge, preserving native rim rows exactly
    at caller's chosen numeric dtype; no implicit caps or averaged seam rows.
    """
    t,u=_plan(profile,plan);off=np.r_[0,np.cumsum(list(map(len,u)))]
    q=[profile.evaluate(a,x)[0] for a,x in zip(u,t)]
    q[0]=profile.lower.points.copy();q[-1]=profile.upper.points.copy()
    p=np.concatenate(q)
    if dtype is not None:
        if np.dtype(dtype).kind!="f":raise ValueError("export point dtype must be floating")
        p=p.astype(dtype)
    f=np.concatenate([phase_zipper(a,b,int(off[i]),int(off[i+1]))for i,(a,b)in enumerate(zip(u[:-1],u[1:]))])
    return p,f,off


def interpolate_ring_values(profile,plan,lower_values,upper_values):
    """Continuous numeric channels, original end input orders. Endpoint rows
    are copied, never interpolated at the seam. For skinning, interpolate
    dense effective joint weights; pack/truncate interior explicitly and copy
    original categorical JOINTS_0 + WEIGHTS_0 endpoints without sorting.
    """
    t,u=_plan(profile,plan)
    a=np.asarray(lower_values);b=np.asarray(upper_values)
    if a.ndim!=2 or b.ndim!=2 or len(a)!=len(profile.lower.points)or len(b)!=len(profile.upper.points)or a.shape[1]!=b.shape[1]:
        raise ValueError("numeric channel endpoint dimensions differ")
    if a.dtype.kind not in "iuf" or b.dtype.kind not in "iuf" or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError("invalid numeric fields")
    q=[a[profile.lower.order].copy()]
    for x,s in zip(t[1:-1],u[1:-1]):
        q.append((1-x)*profile.lower.sample(s,a).values+x*profile.upper.sample(s,b).values)
    q.append(b[profile.upper.order].copy())
    return np.concatenate(q)


def section_metrics(profile,phases,t):
    """Evaluated projected section widths/depths, XZ bounding-box center and
    polygon area (model units); not a fitted ellipse or source measurement.
    """
    s=_phases(phases,True);t=_times(t);P=profile.evaluate(s,t);rec=[]
    for x,p in zip(t,P):
        q=p[:,[0,2]];lo=q.min(0);hi=q.max(0)
        area=abs(np.sum(q[:,0]*np.roll(q[:,1],-1)-q[:,1]*np.roll(q[:,0],-1)))/2
        rec.append(dict(t=float(x),width_depth=(hi-lo).tolist(),bbox_center_xz=((hi+lo)/2).tolist(),xz_area=float(area)))
    return rec


def meridian_diagnostics(profile,phases,t):
    """Analytic local meridian curvature; total turn sampled along meridians.
    This is one directional curvature, not full 2D principal curvature.
    """
    s=_phases(phases);t=_times(t)
    if len(t)<2 or np.any(np.diff(t)<=0):raise ValueError("need increasing diagnostic stations")
    p,v,a=profile.evaluate(s,t,second=True);u=_unit(v)
    turn=np.degrees(np.arccos(np.clip(np.sum(u[1:]*u[:-1],axis=-1),-1,1))).sum(0)
    curvature=np.linalg.norm(np.cross(v,a),axis=-1)/(np.linalg.norm(v,axis=-1)**3)
    if not np.isfinite(curvature).all():raise ValueError("undefined meridian curvature")
    ix=np.unravel_index(curvature.argmax(),curvature.shape)
    return dict(total_tangent_turn_deg=turn,curvature=curvature,
                max_curvature=float(curvature[ix]),max_curvature_t=float(t[ix[0]]),
                max_curvature_phase=float(s[ix[1]]),minimum_radius=None if curvature[ix]==0 else float(1/curvature[ix]))


def profile_mesh_rays(profile,points,faces,phases,t,*,merge_distance,det_epsilon,bary_tolerance=1e-7,batch=64):
    """Measure actual realized triangle surface vs intended radial profile.
    For sampled positive radial rays, distinguish missing, one or multiple
    geometric hit groups; compare radius only on single-hit support. No
    collision/weld/held source or other shape correctness claim.
    """
    P=_points(points,"actual mesh points");F=np.asarray(faces)
    if F.ndim!=2 or F.shape[1]!=3 or not len(F)or F.dtype.kind not in "iu"or F.min()<0 or F.max()>=len(P):
        raise ValueError("expected actual in-range triangle indices")
    merge=_positive(merge_distance,"merge distance");det_epsilon=_positive(det_epsilon,"det epsilon")
    tol=_positive(bary_tolerance,"bary tolerance",True)
    if not isinstance(batch,int)or batch<1:raise ValueError("invalid ray batch")
    s=_phases(phases);t=_times(t);target=profile.evaluate(s,t).reshape(-1,3)
    th=np.tile(2*np.pi*s-np.pi,len(t));d=np.stack((np.sin(th),np.zeros(len(th)),np.cos(th)),1)
    o=np.c_[np.full(len(target),profile.origin[0]),target[:,1],np.full(len(target),profile.origin[1])]
    expected=np.einsum("ij,ij->i",target-o,d)
    tri=P[F];v0=tri[:,0];e1=tri[:,1]-v0;e2=tri[:,2]-v0;hit_count=[];hit_radius=[]
    for j in range(0,len(o),batch):
        D=d[j:j+batch,None,:];O=o[j:j+batch,None,:]
        h=np.cross(D,e2[None]);det=np.sum(e1[None]*h,axis=2);safe=np.where(abs(det)>det_epsilon,det,1.)
        p=O-v0[None];u=np.sum(p*h,axis=2)/safe;q=np.cross(p,e1[None])
        v=np.sum(D*q,axis=2)/safe;r=np.sum(e2[None]*q,axis=2)/safe
        good=(abs(det)>det_epsilon)&(u>=-tol)&(v>=-tol)&(u+v<=1+tol)&(r>0)
        for rr,ok in zip(r,good):
            hit=np.sort(rr[ok]);groups=np.r_[True,np.diff(hit)>merge]if len(hit)else np.array([],bool)
            hit_count.append(int(groups.sum()));hit_radius.append(float(hit.mean())if len(hit)else np.nan)
    count=np.asarray(hit_count);radius=np.asarray(hit_radius);one=count==1;e=abs(radius[one]-expected[one])
    return dict(ray_count=len(count),single_hit_count=int(one.sum()),miss_count=int((count==0).sum()),
                multiple_hit_count=int((count>1).sum()),
                error_mean_p50_p95_max=None if not len(e) else np.r_[e.mean(),np.percentile(e,[50,95,100])].tolist())
