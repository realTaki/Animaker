"""One controlled ring-domain shape-family experiment. Generic geometry
and actual triangle-mask raster; no source geometry/depth/held access.
"""
import numpy as np
from scipy import ndimage as nd
from math import sin,cos,pi
NARC=24;NRING=4
def radial_front(mask):
    if mask.dtype!=np.bool_ or mask.ndim!=2 or not mask.any():raise ValueError('invalid front mask')
    y,x=np.nonzero(mask);origin=np.array([mask.shape[1]/2,mask.shape[0]/2]);center=np.array([(x.min()+x.max()+1)/2,(y.min()+y.max()+1)/2])-origin
    radii=np.array([(x.max()-x.min()+1)/2,(y.max()-y.min()+1)/2])
    if nd.label(mask)[1]!=1 or (nd.binary_fill_holes(mask)^mask).any():raise ValueError('front must be singly connected without holes')
    phi=np.arange(NARC)*2*np.pi/NARC;radiiPhi=[]
    for a in phi:
        u=np.array([np.cos(a),np.sin(a)])
        rr=np.arange(0,np.hypot(*radii)+3,.125)
        p=center+origin+rr[:,None]*u
        ij=np.floor(p).astype(int);ok=(ij[:,0]>=0)&(ij[:,0]<mask.shape[1])&(ij[:,1]>=0)&(ij[:,1]<mask.shape[0]);inside=np.zeros(len(rr),bool);inside[ok]=mask[ij[ok,1],ij[ok,0]]
        if not inside[0]or not inside.any():raise ValueError('non-star centered domain')
        last=np.flatnonzero(inside)[-1]
        if np.count_nonzero(~inside[:last])>2:raise ValueError('non-star source radial silhouette, do not fill')
        radiiPhi.append(rr[last]+.0625)
    return center,radii,np.array(radiiPhi),phi
def mesh_ring(center,radii,radial,phi,params,zprior):
    # Same author topology & five parameters in both domains. theta<=90
    # graph-only vs theta>90 wrapping physical radial domain. Normalize by
    # maximum sampled sin(theta), preserving same actual observed front
    # contour support in both without rescaling per view.
    zc,ax,ay,h,extent=params
    ang=np.arange(1,NRING+1)/NRING*np.deg2rad(extent)
    den=np.max(np.sin(ang));assert den>0
    p=[[center[0],center[1],zprior+zc]];t=[]
    for theta in ang:
        rho=np.sin(theta)/den
        XY=center+rho*radial[:,None]*np.c_[np.cos(phi),np.sin(phi)]
        uv=(XY-center)/radii
        Z=zprior+zc+ax*uv[:,0]+ay*uv[:,1]+h*(np.cos(theta)-1)
        p.extend(np.c_[XY,Z].tolist())
    for j in range(NARC):t.append([0,1+j,1+(j+1)%NARC])
    for k in range(NRING-1):
        start=1+k*NARC;outer=start+NARC
        for j in range(NARC):
            a=start+j;b=start+(j+1)%NARC;c=outer+j;d=outer+(j+1)%NARC
            t.extend([[a,c,d],[a,d,b]])
    p=np.array(p);t=np.array(t,int)
    assert len(p)==1+NRING*NARC and len(t)==NARC+2*NARC*(NRING-1)
    return p,t
def projection(p,yaw,elev,origin=(320.,320.)):
    a,b=np.deg2rad([yaw,elev]);sa,ca=np.sin(a),np.cos(a);sb,cb=np.sin(b),np.cos(b)
    X,Y,Z=p.T;u=origin[0]+X*ca-Z*sa;v=origin[1]+Y*cb+(X*sa+Z*ca)*sb
    d=np.array([sa*cb,-sb,ca*cb])
    return np.c_[u,v],d
def raster(p,t,yaw,elev,shape=(640,640),origin=(320.,320.)):
    # Real candidate triangle coverage with geometric back-face culling
    # and exact pixel-center sample; not source silhouette proxy.
    Q,d=projection(p,yaw,elev,origin)
    n=np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]])
    T=t[(n@d)>1e-10];m=np.zeros(shape,bool)
    for f in T:
        q=Q[f];x0=max(0,int(np.floor(q[:,0].min())));x1=min(shape[1]-1,int(np.ceil(q[:,0].max())));y0=max(0,int(np.floor(q[:,1].min())));y1=min(shape[0]-1,int(np.ceil(q[:,1].max())))
        if x1<x0 or y1<y0:continue
        a,b,c=q;den=(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
        if abs(den)<1e-9:continue
        X=np.arange(x0,x1+1)[None,:]+.5;Y=np.arange(y0,y1+1)[:,None]+.5
        u=((X-a[0])*(c[1]-a[1])-(Y-a[1])*(c[0]-a[0]))/den
        v=((b[0]-a[0])*(Y-a[1])-(b[1]-a[1])*(X-a[0]))/den
        m[y0:y1+1,x0:x1+1]|=(u>=-1e-6)&(v>=-1e-6)&(u+v<=1+1e-6)
    return m
def distance_loss(pred,gt,dist_gt):
    # Fixed symmetric raster-mask distance and IoU; small true rear views
    # have equal per-camera weight, not drowned by frontal area.
    a=int(pred.sum());b=int(gt.sum())
    if not a and not b:return 0.
    if not b:return 2.+min(20.,a/50.)
    if not a:return 22.
    yy,xx=np.nonzero(pred|gt);x0=max(0,xx.min()-1);x1=min(gt.shape[1],xx.max()+2);y0=max(0,yy.min()-1);y1=min(gt.shape[0],yy.max()+2)
    pp=pred[y0:y1,x0:x1];tt=gt[y0:y1,x0:x1];dd=nd.distance_transform_edt(~pp)
    f0=np.minimum(dist_gt[pred],20.).mean();f1=np.minimum(dd[tt],20.).mean();iou=np.sum(pred&gt)/np.sum(pred|gt)
    return .5*(f0+f1)+2.*(1.-iou)
def coordinate_search(center,radii,radial,phi,zprior,observations,initial,wrapped):
    # Same deterministic finite budget per physical model/side; two h sign
    # initializations, not chosen via holdout. No source truth provided.
    views=[(a,b,m,nd.distance_transform_edt(~m))for a,b,m in observations]
    maxh=float(min(30.,1.5*min(radii)))
    tlo,thi=(95.,150.)if wrapped else(35.,90.)
    steps=[np.array([12.,6.,6.,6.,15.])/2**i for i in range(6)]
    records=[];bestAll=None
    for sign in [-1,1]:
        lo=np.array([-240.,-30.,-30.,.5 if sign>0 else -maxh,tlo])
        hi=np.array([240.,30.,30.,maxh if sign>0 else -.5,thi])
        q=np.r_[initial,sign*min(8.,maxh),122.5 if wrapped else 62.5]
        q=np.clip(q,lo,hi);memo={};calls=0
        def evaluate(x):
            nonlocal calls
            calls+=1;k=tuple(x.tolist())
            if k in memo:return memo[k]
            p,t=mesh_ring(center,radii,radial,phi,x,zprior)
            # This objective compares actual raster triangles; no per-view
            # geometry deformation and no source truth. Invalid thin shell
            # numerical degeneracy rejected as objective failure.
            ar=np.linalg.norm(np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]]),axis=1)
            if np.any(ar<1e-8)or not np.isfinite(p).all():val=100.
            else:
                losses=[distance_loss(raster(p,t,a,b,m.shape,(m.shape[1]/2,m.shape[0]/2)),m,dd)for a,b,m,dd in views]
                val=float(np.mean(losses))
            memo[k]=val;return val
        initialCost=evaluate(q);best=initialCost;trace=[]
        # 6 levels, two complete coordinate sweeps per level, two proposed
        # directions per coordinate: 121 calls including initial. Exactly same
        # proposal budget for both domains and sign branches.
        for step in steps:
            for _ in range(2):
                for j,d in enumerate(step):
                    x=q.copy();x[j]=np.clip(x[j]-d,lo[j],hi[j]);y=q.copy();y[j]=np.clip(y[j]+d,lo[j],hi[j])
                    a=evaluate(x);b=evaluate(y)
                    if a<best-1e-10 and a<=b:q=x;best=a
                    elif b<best-1e-10:q=y;best=b
            trace.append(best)
        info=dict(sign=sign,initialCost=initialCost,finalCost=best,proposalCalls=calls,uniqueRasterEvaluations=len(memo),finalParams=q.tolist(),costByLevel=trace)
        records.append(info)
        if bestAll is None or best<bestAll[0]:bestAll=(best,q.copy())
    return bestAll[1],{'signTrials':records,'selectedTrainObjective':bestAll[0],'parameterCount':5,'sameMeshVertexCount':1+NARC*NRING,'sameMeshTriangleCount':NARC+2*NARC*(NRING-1)}
