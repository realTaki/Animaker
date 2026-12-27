"""Fit one front-visible thin surface to registered horizontal yaw masks.

Coordinate convention (pixels): origin is common to all images, X screen
right, Y screen down, Z forward. u=origin_x+X*cos(yaw)-Z*sin(yaw),
v=origin_y+Y. Assumes orthographic yaw only, fixed scale and shape.
No pose estimation, segmentation, perspective, pitch, roll, hidden surface,
thick volume, actual occlusion inference, or whole-assembly certification.
"""
import numpy as np
from scipy.optimize import lsq_linear
from scipy import ndimage as nd
from collections.abc import Mapping
from collections import Counter
from numbers import Real
import cv2

MAX_PIXELS=2_500_000
MAX_BOUNDARY_VERTICES=2048

def _number(x,name,positive=False):
    if isinstance(x,(bool,np.bool_)) or not isinstance(x,Real) or not np.isfinite(x) or (positive and x<=0):
        raise ValueError(f"{name} must be a finite{' positive' if positive else ''} real")
    return float(x)

def _mask(a,name):
    if not isinstance(a,np.ndarray) or a.dtype!=np.bool_ or a.ndim!=2 or min(a.shape)<3 or a.size>MAX_PIXELS:
        raise ValueError(f'{name} must be a 2D boolean mask within pixel budget')
    return a

def _front(a):
    a=_mask(a,'front')
    if a.sum()<9 or a[0].any() or a[-1].any() or a[:,0].any() or a[:,-1].any():
        raise ValueError('front needs a visible interior footprint; clipped/empty/tiny domain')
    if nd.label(a)[1]!=1 or not np.array_equal(nd.binary_fill_holes(a),a):
        raise ValueError('front must be one four-connected region without holes')
    return a

def _origin(mask,value):
    if value is None:return np.array([mask.shape[1]/2.,mask.shape[0]/2.])
    z=np.asarray(value)
    if z.shape!=(2,) or z.dtype.kind not in 'fiu' or not np.isfinite(z).all() or np.max(abs(z),initial=0)>1e6:
        raise ValueError('origin must be two finite pixel coordinates')
    return z.astype(float)

def _model(model):
    if not isinstance(model,str) or model not in ('plane','quadratic','ribbon-cubic'):
        raise ValueError('model must be plane, quadratic or ribbon-cubic')
    return {'plane':3,'quadratic':6,'ribbon-cubic':5}[model]

def signed_area(p):
    return .5*float(np.sum(p[:,0]*np.roll(p[:,1],-1)-p[:,1]*np.roll(p[:,0],-1)))

def cross2(a,b):
    return a[...,0]*b[...,1]-a[...,1]*b[...,0]

def boundary_mesh(mask,subdivide=True,*,image_origin_px=None,tolerance_px=.5):
    """Create independent indexed triangles for one observed front domain.

    Input is one unclipped hole-free boolean silhouette component. Return
    (xy, triangles, receipt). Concave polygon retained; optional single
    shared-edge subdivision. This is an open patch, never a closed solid.
    """
    mask=_front(mask);origin=_origin(mask,image_origin_px)
    if type(subdivide) is not bool:raise ValueError('subdivide must be boolean')
    tolerance_px=_number(tolerance_px,'tolerance_px',True)
    if tolerance_px>2:raise ValueError('tolerance exceeds contour resolution budget')
    # Upsample pixel cells; fixed subpixel contour convention.
    a=cv2.resize(mask.astype(np.uint8),None,fx=4,fy=4,interpolation=cv2.INTER_NEAREST)
    cont,_=cv2.findContours(a,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if len(cont)!=1:raise ValueError('expected one contour')
    q=(cv2.approxPolyDP(cont[0],tolerance_px*4.,True)[:,0].astype(float)+.5)/4-origin
    if signed_area(q)<0:q=q[::-1].copy()
    if len(q)<3 or len(q)>MAX_BOUNDARY_VERTICES or len(np.unique(q,axis=0))!=len(q) or abs(signed_area(q))<1e-8:
        raise ValueError('non-simple, degenerate or overly dense 2D contour')
    # Explicit non-neighbour crossing, touch, overlap check after contour
    # approximation. Bounding boxes prune disjoint collinear segments.
    for i in range(len(q)):
        a,b=q[i],q[(i+1)%len(q)]
        for j in range(i+2,len(q)):
            if (j+1)%len(q)==i:continue
            c,d=q[j],q[(j+1)%len(q)]
            if np.any(np.maximum(a,b)<np.minimum(c,d)) or np.any(np.maximum(c,d)<np.minimum(a,b)):continue
            o1,o2=cross2(b-a,c-a),cross2(b-a,d-a);o3,o4=cross2(d-c,a-c),cross2(d-c,b-c)
            if o1*o2<=0 and o3*o4<=0:raise ValueError('approximated polygon self-intersects')
    order=list(range(len(q)));F=[]
    # Deterministic ear clipping preserves actual concavities.
    for _ in range(len(q)**2):
        if len(order)==3:F.append(order.copy());break
        picked=False
        for k,b in enumerate(order):
            a=order[k-1];c=order[(k+1)%len(order)];A,B,C=q[[a,b,c]]
            if cross2(B-A,C-A)<=1e-9:continue
            ids=[i for i in order if i not in [a,b,c]]
            p=q[ids];v0=cross2(B-A,p-A);v1=cross2(C-B,p-B);v2=cross2(A-C,p-C)
            if np.any((v0>=-1e-9)&(v1>=-1e-9)&(v2>=-1e-9)):continue
            F.append([a,b,c]);order.pop(k);picked=True;break
        if not picked:raise ValueError('non-simple or degenerate mask polygon')
    else:raise ValueError('ear clipping failed')
    T=np.asarray(F,int)
    if len(T)!=len(q)-2:raise ValueError('ear topology mismatch')
    a0=cross2(q[T[:,1]]-q[T[:,0]],q[T[:,2]]-q[T[:,0]])
    if np.any(a0<=1e-10)or abs(a0.sum()/2-signed_area(q))>1e-7:
        raise ValueError('degenerate triangulation')
    receipt={'observedFrontPixels':int(mask.sum()),'original2DContourPoints':len(cont[0]),'simplifiedBoundaryVertices':len(q),'meshFrontAreaPx2':signed_area(q)}
    if not subdivide:return q,T,receipt
    P=q.tolist();ed={};F=[]
    def mv(a,b):
        k=tuple(sorted((a,b)))
        if k not in ed:ed[k]=len(P);P.append(((q[a]+q[b])/2).tolist())
        return ed[k]
    for a,b,c in T:
        u,v,w=mv(a,b),mv(b,c),mv(c,a);F.extend([[a,u,w],[u,b,v],[v,c,w],[u,v,w]])
    P=np.array(P,float);F=np.array(F,int)
    ar=cross2(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]])
    if not (ar>1e-10).all() or abs(ar.sum()/2-signed_area(q))>1e-7:
        raise ValueError('degenerate or inconsistent indexed triangulation')
    receipt['meshFrontAreaPx2']=float(ar.sum()/2)
    return P,F,receipt

def intervals(row):
    """Pixel-edge half-open runs of a boolean scanline."""
    if not isinstance(row,np.ndarray) or row.ndim!=1 or row.dtype!=np.bool_:
        raise ValueError('row must be a 1D bool mask')
    p=np.r_[False,row,False].astype(np.int8);a=np.flatnonzero(np.diff(p))
    return list(zip(a[::2],a[1::2]))

def feature(xy,center,radii,model):
    """Fixed plane/quad depth basis. Coefficients are in pixels."""
    _model(model);xy=np.asarray(xy);center=np.asarray(center);radii=np.asarray(radii)
    if xy.ndim<1 or xy.shape[-1]!=2 or xy.dtype.kind not in 'fiu' or not np.isfinite(xy).all():
        raise ValueError('xy must be finite numeric coordinates with final dimension 2')
    if center.shape!=(2,) or radii.shape!=(2,) or center.dtype.kind not in 'fiu' or radii.dtype.kind not in 'fiu' or not np.isfinite(center).all() or not np.isfinite(radii).all() or np.any(radii<=0):
        raise ValueError('center and positive radii must be finite pairs')
    with np.errstate(over='ignore',invalid='ignore',divide='ignore'):
        q=(xy.astype(float)-center.astype(float))/radii.astype(float)
    if not np.isfinite(q).all() or np.max(abs(q),initial=0)>1e100:raise ValueError('basis overflow')
    x,y=q[...,0],q[...,1];one=np.ones_like(x)
    basis=[one,x,y]
    if model=='quadratic':basis.extend([x*x,x*y,y*y])
    elif model=='ribbon-cubic':basis.extend([x*x,x*x*x])
    return np.stack(basis,axis=-1)

def _correspondence(front,obs,angles,origin,ribbon=False):
    # Only registered equal epipolar rows with identical run counts.
    # Missing/split/very narrow/grazing input is unobserved, never zero.
    y,x=np.nonzero(front);yy=np.unique(y)if ribbon else np.arange(y.min()+1,y.max(),2);rows=[];d=[]
    for a in angles:
        t=obs[a];area=int(t.sum());used=0;missing=0;split=0
        if area<.12*front.sum():
            d.append(dict(yaw=a,visiblePixels=area,excluded='grazing/hidden <12% front area'));continue
        for y in yy:
            l=intervals(front[y]);r=intervals(t[y])
            if not l:continue
            if not r:missing+=1;continue
            if len(l)!=len(r) or (ribbon and len(l)>2):split+=1;continue
            for p,q in zip(l,r):
                if not ribbon and (p[1]-p[0]<2 or q[1]-q[0]<1):continue
                for x,X in zip(p,q):
                    rows.append(dict(yaw=a,source=[float(x)-origin[0],float(y)+.5-origin[1]],target=float(X)-origin[0]));used+=1
        d.append(dict(yaw=a,visiblePixels=area,acceptedBoundaryCorrespondences=used,missingRows=missing,differentIntervalRows=split))
    return rows,d

def _fit_depth(front,obs,angles,model,zprior,*,image_origin_px=None,
              intercept_bound_px=240.,shape_bound_px=60.,ribbon=False,assume_continuous_component=False):
    """Fit a plane (3) or shallow quadratic (6) in a fixed front domain.

    obs maps explicitly grouped component masks to calibrated yaw degrees.
    All declared observed images have same pixel size/origin/scale.
    Return (coefficients or None, report, center or None, radii or None).
    A None fit means insufficient/invalid observation geometry, not
    fabricated shape. Camera estimation/semantic identity are caller work.
    """
    front=_ribbon_front(front,assume_continuous_component)if ribbon else _front(front)
    origin=_origin(front,image_origin_px);K=_model(model)
    zprior=_number(zprior,'zprior');intercept_bound_px=_number(intercept_bound_px,'intercept_bound_px',True);shape_bound_px=_number(shape_bound_px,'shape_bound_px',True)
    if max(abs(zprior),intercept_bound_px,shape_bound_px)>1e6:raise ValueError('unreasonable pixel-depth scale')
    if not isinstance(obs,Mapping):raise ValueError('obs must be yaw to bool-mask mapping')
    try:angles=[_number(a,'yaw')for a in angles]
    except TypeError as e:raise ValueError('angles must be an iterable of calibrated yaw')from e
    if len(angles)<2 or len(set(angles))!=len(angles) or any(abs(a)>=180 or abs(a)<1e-6 for a in angles):
        raise ValueError('need at least two distinct nonzero calibrated yaw values in (-180,180)')
    for a in angles:
        if a not in obs:raise ValueError('missing declared observation mask')
        if _mask(obs[a],'observation').shape!=front.shape:raise ValueError('all masks must be same registered dimensions')
        t=obs[a]
        if t[0].any()or t[-1].any()or t[:,0].any()or t[:,-1].any():
            raise ValueError('observation touches image border; cropped edges are unknown')
    y,x=np.nonzero(front);center=np.array([(x.min()+x.max()+1)/2,(y.min()+y.max()+1)/2])-origin
    radii=np.array([max(1.,(x.max()-x.min()+1)/2),max(1.,(y.max()-y.min()+1)/2)])
    rows,info=_correspondence(front,obs,angles,origin,ribbon);A=[];B=[];weights=[]
    count=Counter(tuple(q['source'])for q in rows)
    for q in rows:
        s=np.asarray(q['source']);t=np.deg2rad(q['yaw']);a=-np.sin(t)*feature(s,center,radii,model)
        b=q['target']-s[0]*np.cos(t)+np.sin(t)*zprior
        A.append(a);B.append(b);weights.append(1/count[tuple(q['source'])])
    A=np.asarray(A).reshape(-1,K);B=np.asarray(B);w0=np.asarray(weights)
    Q=A*np.sqrt(w0[:,None]);sv=np.linalg.svd(Q,compute_uv=False)if len(Q)else np.array([])
    rank=np.linalg.matrix_rank(Q)if len(Q)else 0;cond=float(sv[0]/sv[-1])if len(sv)>=K and sv[-1]>0 else None
    meta={'parameters':K,'rank':int(rank),'condition':cond,'sourceXYCenterPx':center.tolist(),'sourceXYHalfExtentsPx':radii.tolist(),'genericPriorZPx':zprior,'correspondences':len(rows),'sourceUniqueBoundaryPoints':len(count),'trainViews':info}
    if len(rows)<max(20,K*(4 if ribbon else 3)) or rank<K or cond is None or cond>1000 or len(set(q['yaw']for q in rows))<2:
        meta['rejected']='insufficient registered 2D row observations';return None,meta,None,None
    # Each source edge has total weight <= 1 across correlated cameras.
    # Robust pseudo-Huber IRLS with fixed mild curvature regularization.
    reg=np.diag([.03,.05,.05]+([.15,.15,.15]if model=='quadratic'else ([.15,.15]if model=='ribbon-cubic'else [])))
    lo=np.r_[-intercept_bound_px,np.full(K-1,-shape_bound_px)];hi=np.r_[intercept_bound_px,np.full(K-1,shape_bound_px)]
    d=np.zeros(K)
    for _ in range(8):
        e=A@d-B;rob=(1+(e/2.)**2)**(-.25);weight=np.sqrt(w0)*rob
        fit=lsq_linear(np.r_[A*weight[:,None],reg],np.r_[B*weight,np.zeros(K)],bounds=(lo,hi),tol=1e-10,max_iter=100)
        if not fit.success or not np.isfinite(fit.x).all():raise ValueError('depth fit did not converge')
        d=fit.x
    # A monotone forward-facing scanline projection is a prerequisite, not
    # proof of complete visibility. Record local violation on actual rows.
    invalid=0
    for q in rows:
        xx=(q['source'][0]-center[0])/radii[0];yy=(q['source'][1]-center[1])/radii[1]
        dz=(d[1]+(2*d[3]*xx+d[4]*yy if K==6 else (2*d[3]*xx+3*d[4]*xx*xx if K==5 else 0.)))/radii[0];a=np.deg2rad(q['yaw'])
        invalid+=int(np.cos(a)-np.sin(a)*dz<=0)
    meta.update(coefficientsPx=d.tolist(),unweightedFitBoundaryMAEPx=float(np.mean(abs(A@d-B))),badMonotoneRows=invalid)
    if invalid>.1*len(rows):meta['rejected']='monotone patch projection invalid for >10% training rows';return None,meta,None,None
    return d,meta,center,radii


def fit_depth(front,obs,angles,model,zprior,*,image_origin_px=None,
              intercept_bound_px=240.,shape_bound_px=60.):
    """Fit plane/quadratic on one hole-free, unclipped front component."""
    if not isinstance(model,str) or model not in ('plane','quadratic'):raise ValueError('patch model must be plane or quadratic')
    return _fit_depth(front,obs,angles,model,zprior,image_origin_px=image_origin_px,
                      intercept_bound_px=intercept_bound_px,shape_bound_px=shape_bound_px)

def _ribbon_front(mask,assume_continuous_component):
    mask=_mask(mask,'front ribbon')
    if type(assume_continuous_component) is not bool:raise ValueError('continuity hypothesis must be explicit boolean')
    if mask.sum()<9 or mask[0].any()or mask[-1].any()or mask[:,0].any()or mask[:,-1].any():
        raise ValueError('ribbon front clipped/tiny/empty')
    yy,xx=np.nonzero(mask);cols=np.unique(xx);gaps=np.diff(cols)-1
    if len(cols)<12 or len(cols)/(cols[-1]-cols[0]+1)<.9 or gaps.max(initial=0)>2:
        raise ValueError('insufficient ribbon columns or unknown gap >2px')
    for x in cols:
        y=np.flatnonzero(mask[:,x])
        if np.diff(y).max(initial=1)>1:raise ValueError('multiple vertical intervals; not a single observed thin strip')
    if (gaps.max(initial=0)>0 or nd.label(mask)[1]>1)and not assume_continuous_component:
        raise ValueError('fragmented ribbon mask needs explicit known-component continuity hypothesis')
    return mask

def ribbon_mesh(mask,*,stations=17,image_origin_px=None,assume_continuous_component=False):
    """Construct one x-monotone open ribbon from actually observed columns.

    If the mask is fragmented, continuity is NOT inferred: caller must
    explicitly provide a single-component continuity HYPOTHESIS. Raw
    masks are unchanged and gaps recorded. Large gaps/multiple bands
    rejected. The candidate interpolates a cubic centerline and positive
    widths; it can predict an unobserved gap and must be evaluated.
    Return xy, triangles, center, radii, receipt.
    """
    mask=_ribbon_front(mask,assume_continuous_component)
    if isinstance(stations,(bool,np.bool_)) or not isinstance(stations,(int,np.integer)) or stations<4 or stations>257:
        raise ValueError('stations must be an integer 4..257')
    origin=_origin(mask,image_origin_px);ys,xs=np.nonzero(mask);cols=np.unique(xs);s=cols[0];e=cols[-1]+1;gap=np.diff(cols)-1
    yc=np.array([np.where(mask[:,x])[0].mean()+.5 for x in cols])
    widths=np.array([np.ptp(np.where(mask[:,x])[0])+1 for x in cols])
    xx=2*(cols+.5-s)/(e-s)-1;A=np.c_[np.ones(len(xx)),xx,xx**2,xx**3]
    def robust(values):
        d=np.linalg.lstsq(A,values,rcond=None)[0]
        for _ in range(5):
            r=A@d-values;w=(1+(r/1.5)**2)**(-.25)
            d=np.linalg.lstsq(A*w[:,None],values*w,rcond=None)[0]
        return d
    cy=robust(yc-origin[1]);cw=robust(np.log(widths.astype(float)))
    x=np.linspace(s,e,stations);t=2*(x-s)/(e-s)-1;B=np.c_[np.ones(stations),t,t*t,t**3]
    yy=B@cy;wid=np.exp(B@cw)
    if not np.isfinite(wid).all()or wid.min()<.15 or wid.max()>2*widths.max():
        raise ValueError('ribbon profile invalid thickness')
    P=[];F=[]
    for x,y,w in zip(x-origin[0],yy,wid):P.extend([[x,y-w/2],[x,y+w/2]])
    for i in range(stations-1):
        a=2*i;b=a+1;c=a+2;d=a+3;F.extend([[a,c,b],[c,d,b]])
    P=np.array(P);F=np.array(F,int);ar=cross2(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]])
    if not np.isfinite(P).all()or not (ar>1e-10).all():raise ValueError('invalid ribbon triangle')
    center=np.array([(s+e)/2,(ys.min()+ys.max()+1)/2])-origin;radii=np.array([(e-s)/2,(ys.max()-ys.min()+1)/2])
    receipt={'visibleColumns':len(cols),'unknownColumnIndices':sorted(set(range(s,e))-set(cols)),'maxUnknownGapColumns':int(gap.max(initial=0)),
             'sourceVisiblePixels':int(mask.sum()),'continuousExplicitPrior':assume_continuous_component,'stationCount':stations,
             'observedMedianVerticalWidthPx':float(np.median(widths)),'centerlineCubicFitMAEPx':float(np.mean(abs(A@cy-(yc-origin[1])))),
             'stationWidthPxRange':[float(wid.min()),float(wid.max())]}
    return P,F,center,radii,receipt

def fit_ribbon_depth(front,obs,angles,model,zprior,*,image_origin_px=None,
                     intercept_bound_px=240.,shape_bound_px=60.,assume_continuous_component=False):
    """Plane(3) or ribbon-cubic(5): cubic X depth plus linear Y slope.

    The same robust solver and camera convention as fit_depth. Actual
    original thin-mask rows (never filled) with <=2 matching intervals;
    no invisible true correspondences or arbitrary full surface claim.
    """
    if not isinstance(model,str) or model not in ('plane','ribbon-cubic'):raise ValueError('ribbon model must be plane or ribbon-cubic')
    return _fit_depth(front,obs,angles,model,zprior,image_origin_px=image_origin_px,
                      intercept_bound_px=intercept_bound_px,shape_bound_px=shape_bound_px,
                      ribbon=True,assume_continuous_component=assume_continuous_component)
