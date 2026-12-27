"""Private narrow optical crease strip hypothesis; no source geometry in fit.

Observed raster columns may be disconnected by sampling. Given an explicitly
isolated *single physical component label*, one smooth continuous strip is
a testable prior, not an automatic gap-fill. Raw masks remain unchanged.
Reject large missing spans, report exact gaps, compare actual held visibility.
"""
import numpy as np
from scipy.optimize import lsq_linear
from collections import Counter
def intervals(row):
    a=np.flatnonzero(np.diff(np.r_[False,row,False].astype(np.int8)))
    return list(zip(a[::2],a[1::2]))
def prof(front,stations=17):
    if front.dtype!=np.bool_ or front.ndim!=2 or front.sum()<9:raise ValueError('invalid front mask')
    H,W=front.shape;origin=np.array([W/2,H/2])
    ys,xs=np.nonzero(front);cols=np.unique(xs);s=cols[0];e=cols[-1]+1
    gap=np.diff(cols)-1
    if gap.max(initial=0)>2:raise ValueError('unobserved >2px interior gap; no continuous strip hypothesis by default')
    if len(cols)<12 or len(cols)/(e-s)<.9:raise ValueError('insufficient visible columns')
    yc=np.array([np.where(front[:,x])[0].mean()+.5 for x in cols])
    # Observed vertical pixel extent only on actual visible columns;
    # do not assume a missing column has zero width or copy adjacent masks.
    widths=np.array([np.ptp(np.where(front[:,x])[0])+1 for x in cols])
    xx=2*(cols+.5-s)/(e-s)-1
    A=np.c_[np.ones(len(xx)),xx,xx**2,xx**3]
    def robust(values):
        d=np.linalg.lstsq(A,values,rcond=None)[0]
        for _ in range(5):
            r=A@d-values;w=(1+(r/1.5)**2)**(-.25)
            d=np.linalg.lstsq(A*w[:,None],values*w,rcond=None)[0]
        return d
    cy=robust(yc-origin[1]);cw=robust(np.log(widths.astype(float)))
    x=np.linspace(s,e,stations);t=2*(x-s)/(e-s)-1;B=np.c_[np.ones(stations),t,t*t,t**3]
    yy=B@cy;wid=np.exp(B@cw)
    if not np.isfinite(wid).all()or wid.min()<.15 or wid.max()>2*widths.max():raise ValueError('thin profile invalid thickness')
    p=[];F=[]
    for x,y,w in zip(x-origin[0],yy,wid):p.extend([[x,y-w/2],[x,y+w/2]])
    for i in range(stations-1):
        a=2*i;b=a+1;c=a+2;d=a+3;F.extend([[a,c,b],[c,d,b]])
    p=np.array(p);F=np.array(F)
    center=np.array([(s+e)/2,(ys.min()+ys.max()+1)/2])-origin
    radii=np.array([(e-s)/2,(ys.max()-ys.min()+1)/2])
    receipt={'visibleColumns':len(cols),'unknownColumnIndices':sorted(set(range(s,e))-set(cols)),
      'maxUnknownGapColumns':int(gap.max(initial=0)),'sourceVisiblePixels':int(front.sum()),'continuousExplicitPrior':True,'stationCount':stations,
      'observedMedianVerticalWidthPx':float(np.median(widths)),'centerlineCubicFitMAEPx':float(np.mean(abs(A@cy-(yc-origin[1])))),
      'stationWidthPxRange':[float(wid.min()),float(wid.max())]}
    return p,F,center,radii,receipt
def basis(xy,center,radii,model):
    x,y=((np.asarray(xy)-center)/radii).T
    f=[np.ones_like(x),x,y]
    if model=='curved':f.extend([x*x,x*x*x])
    elif model!='plane':raise ValueError('model')
    return np.stack(f,axis=-1)
def fit_strip(front,obs,angles,center,radii,zprior,model):
    H,W=front.shape;origin=np.array([W/2,H/2]);rows=[];info=[];K=3 if model=='plane'else 5
    yy=np.unique(np.nonzero(front)[0])
    for a in angles:
        pred=obs[a];n=0;missing=0;badRuns=0;area=int(pred.sum())
        if area<.12*front.sum():
            info.append(dict(yaw=a,visiblePixels=area,excluded='grazing/empty unknown'));continue
        for y in yy:
            l=intervals(front[y]);r=intervals(pred[y])
            if not r:missing+=1;continue
            # At most TWO rays across arch branches, same observed run count.
            # Fragmented/split rows are not repaired or assumed to be zero.
            if len(l)!=len(r)or len(l)>2:
                badRuns+=1;continue
            for L,R in zip(l,r):
                for x,X in zip(L,R):rows.append(dict(yaw=a,src=[float(x)-origin[0],float(y)+.5-origin[1]],target=float(X)-origin[0]));n+=1
        info.append(dict(yaw=a,visiblePixels=area,matched=n,missingRows=missing,rejectedSplitRows=badRuns))
    C=Counter(tuple(q['src'])for q in rows)
    A=[];B=[];w=[]
    for q in rows:
        s=np.array(q['src']);a=np.deg2rad(q['yaw']);A.append(-np.sin(a)*basis(s,center,radii,model));B.append(q['target']-s[0]*np.cos(a)+np.sin(a)*zprior);w.append(1/C[tuple(q['src'])])
    A=np.array(A).reshape(-1,K);B=np.array(B);w=np.array(w);Q=A*np.sqrt(w[:,None]);sv=np.linalg.svd(Q,compute_uv=False)if len(Q)else []
    rank=int(np.linalg.matrix_rank(Q))if len(Q)else 0;condition=float(sv[0]/sv[-1])if len(sv)>=K and sv[-1]>0 else None
    r=dict(parameters=K,rank=rank,condition=condition,nRows=len(A),uniqueSourceBoundaryPoints=len(C),trainViews=info)
    if len(rows)<max(20,K*4)or rank<K or condition is None or condition>1000 or len(set(q['yaw']for q in rows))<2:
        r['rejected']='insufficient direct thin-strip row matches';return None,r
    d=np.zeros(K);R=np.diag([.03,.05,.05]+([.15,.15]if K==5 else []));lo=np.r_[-240.,np.full(K-1,-60.)];hi=-lo
    for _ in range(8):
        e=A@d-B;weight=np.sqrt(w)*(1+(e/2.)**2)**(-.25)
        sol=lsq_linear(np.r_[A*weight[:,None],R],np.r_[B*weight,np.zeros(K)],bounds=(lo,hi),tol=1e-10,max_iter=100)
        if not sol.success:raise ValueError('failed strip solve')
        d=sol.x
    invalid=0
    for q in rows:
        x=(q['src'][0]-center[0])/radii[0];dz=(d[1]+(2*d[3]*x+3*d[4]*x*x if K==5 else 0.))/radii[0];a=np.deg2rad(q['yaw']);invalid+=int(np.cos(a)-np.sin(a)*dz<=0)
    r.update(coefficientsPx=d.tolist(),fitBoundaryMAEPx=float(np.mean(abs(A@d-B))),nonmonotoneRows=invalid)
    if invalid>.1*len(rows):r['rejected']='ordered projection invalid >10% rows';return None,r
    return d,r
