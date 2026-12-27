"""Original semantic surface chart for one observed HJT eye-region patch.
Two training resolutions estimate a bounded single fixed z(x,y) surface;
no source P/I reused in the candidate. Oracle true depth supplies training
observations/correspondence and is NOT available in design/video exam tasks.
"""
from pathlib import Path
# import helpers without repeating prior closed-hull tests
src=Path(__file__).with_name('visible_hull.py').read_text().split('# Validate raster and camera')[0]
exec(src,globals())
import cv2
from scipy.spatial import Delaunay
from scipy.sparse import csr_matrix,eye,vstack
from scipy.optimize import lsq_linear
from collections import defaultdict
train=[load(q)for q in receipt['groups']['fit_horizontal']['face_bare']]
held=[load(q)for a in ['held_yaw','held_elevation']for q in receipt['groups'][a]['face_bare']]
front=next(x for x in train if x['yaw']==0);mask=front['part']==2
# A visible source-domain hypothesis, not true hidden region. Fill enclosed
# pupil/brow occlusion holes for a continuous underlying eye patch, but not
# concave exterior notches. No actual source topology or source vertex positions.
mask=nd.binary_fill_holes(nd.binary_closing(mask,iterations=1))
lab,n=nd.label(mask,np.ones((3,3),bool));counts=np.bincount(lab.ravel());counts[0]=0;mask=lab==np.argmax(counts)
bbox=np.r_[np.where(mask)[1].min(),np.where(mask)[0].min(),np.where(mask)[1].max(),np.where(mask)[0].max()]
rng=np.random.default_rng(20261227)
def make_chart(h):
    c,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE);q=max(c,key=cv2.contourArea).reshape(-1,2).astype(float);q=np.r_[q,q[:1]];d=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))];u=np.arange(max(12,int(np.round(d[-1]/(h/2)))))/(max(12,int(np.round(d[-1]/(h/2)))))*d[-1];boundary=np.c_[np.interp(u,d,q[:,0]),np.interp(u,d,q[:,1])]
    pts=[[x,y]for x in np.arange(bbox[0]+h/2,bbox[2],h)for y in np.arange(bbox[1]+h/2,bbox[3],h)if mask[int(round(y)),int(round(x))]]
    p=np.unique(np.rint(np.r_[boundary,np.asarray(pts)]*1000)/1000,axis=0)-320
    tri=Delaunay(p);T=tri.simplices.copy()
    # Interior support check at centroid and 3 samples per edge. One-pixel
    # dilation only for numerical polygon-border interpolation; never convex hull fill.
    q=p[T]+320;ss=[q.mean(1)]
    for k in range(3):
        for w in [.25,.5,.75]:ss.append((1-w)*q[:,k]+w*q[:,(k+1)%3])
    allowed=nd.binary_dilation(mask,iterations=1);keep=np.ones(len(T),bool)
    for s in ss:
        a=np.rint(s).astype(int);valid=(a[:,0]>=0)&(a[:,0]<640)&(a[:,1]>=0)&(a[:,1]<640);ok=np.zeros(len(a),bool);ok[valid]=allowed[a[valid,1],a[valid,0]];keep&=ok
    # Retain connected domain sharing real edges; reject detached fragments,
    # record removals rather than treat them as independent semantic faces.
    # Degenerate near-collinear contour triangles may be numerically
    # oriented inconsistently after Float32 export. Remove them in 2D
    # before topology selection, with a fixed 0.05 raw-px^2 cross threshold
    # applied equally to both sampling budgets and every candidate.
    q=p[T];cross2=(q[:,1,0]-q[:,0,0])*(q[:,2,1]-q[:,0,1])-(q[:,1,1]-q[:,0,1])*(q[:,2,0]-q[:,0,0])
    slivers=int(np.sum(keep & (np.abs(cross2)<=.05)));keep &= abs(cross2)>.05
    E=defaultdict(list)
    for i,t in enumerate(T):
        if keep[i]:
            for a,b in zip(t,np.roll(t,-1)):E[tuple(sorted((a,b)))].append(i)
    graph=defaultdict(list)
    for ids in E.values():
        for i in ids:graph[i]+=[j for j in ids if j!=i]
    active=set(np.flatnonzero(keep).tolist());groups=[]
    while active:
        st=[active.pop()];g=[]
        while st:
            i=st.pop();g.append(i)
            for j in graph[i]:
                if j in active:active.remove(j);st.append(j)
        groups.append(g)
    g=max(groups,key=len);valid=np.zeros(len(T),bool);valid[g]=True;ids=np.unique(T[valid]);lookup=np.full(len(p),-1,int);lookup[ids]=np.arange(len(ids))
    F=lookup[T[valid]]
    # actual open surface front orientation in X/Ydown/Zfront.
    q=p[ids][F];A=(q[:,1,0]-q[:,0,0])*(q[:,2,1]-q[:,0,1])-(q[:,1,1]-q[:,0,1])*(q[:,2,0]-q[:,0,0]);F[A<0]=F[A<0][:,[0,2,1]]
    return p[ids],F,tri,valid,lookup,dict(maskDerivedBoundarySamples=len(boundary),interiorCandidates=len(pts),rejectedDisconnectedTriangles=int(keep.sum()-valid.sum()),rejectedNumericalSliverTriangles=slivers)
def observed_points(r,limit=2200):
    ids=np.flatnonzero((r['part']==2)&r['m']);n=len(ids);ix=rng.choice(ids,min(n,limit),replace=False);yy,xx=np.unravel_index(ix,r['m'].shape);mat,d=basis(r['yaw'],r['pitch'])
    xyz=(xx+.5-320)[:,None]*mat[0,:3]+(yy+.5-320)[:,None]*mat[1,:3]+r['depth'][yy,xx,None]*d
    return xyz,xx+.5,yy+.5
def build_observations(tri,good,lookup,n):
    global rng
    rng=np.random.default_rng(20261227)
    rows=[];cols=[];val=[];Z=[];U=[];S=[];stats=[];k=0
    for r in train:
        p,u,v=observed_points(r);si=tri.find_simplex(p[:,:2]);ok=si>=0;ok[ok]&=good[si[ok]];p=p[ok];u=u[ok];si=si[ok]
        T=tri.transform[si];bar=np.einsum('nij,nj->ni',T[:,:2,:],p[:,:2]-T[:,2,:]);bar=np.c_[bar,1-bar.sum(1)]
        ix=lookup[tri.simplices[si]];assert (ix>=0).all()
        rows.extend(np.repeat(np.arange(k,k+len(p)),3));cols.extend(ix.ravel());val.extend(bar.ravel());k+=len(p)
        a=np.deg2rad(r['yaw']);Z.extend(p[:,2]);U.extend(u-320-p[:,0]*np.cos(a));S.extend(np.full(len(p),-np.sin(a)))
        stats.append(dict(yaw=r['yaw'],acceptedCorrespondences=len(p),actualSampled=min(2200,int(np.sum(r['part']==2)))))
    B=csr_matrix((val,(rows,cols)),shape=(k,n))
    return B,np.asarray(Z),np.asarray(U),np.asarray(S),stats
def smooth(F,n):
    adj=[set()for _ in range(n)]
    for f in F:
        for i,j in zip(f,np.roll(f,-1)):adj[i].add(j);adj[j].add(i)
    R=[];C=[];V=[]
    for i,j in enumerate(adj):
        R.append(i);C.append(i);V.append(1.)
        for v in j:R.append(i);C.append(v);V.append(-1/len(j))
    return csr_matrix((V,(R,C)),shape=(n,n))
def solve(B,target,initial,L,low,high):
    n=B.shape[1];z=np.full(n,initial);history=[]
    for _ in range(6):
        e=B@z-target;w=(1+(e/4)**2)**(-.25);A=vstack([B.multiply(w[:,None]),2.0*L,.08*eye(n)]).tocsr()
        rhs=np.r_[target*w,np.zeros(n),np.full(n,.08*initial)]
        rr=lsq_linear(A,rhs,bounds=(low,high),tol=1e-6,max_iter=200);z=rr.x
        if not rr.success or not np.isfinite(z).all():raise ValueError('chart fit did not converge')
        history.append(float(np.mean(abs(B@z-target))))
    return z,history
# Use original other source components only as known evaluation occluders.
# They are NEVER included in candidate mesh artifacts.
other=I[(Part<=6)&(Part!=2)]
occluders=[zrender(P,other,q['yaw'],q['pitch'])for q in held]
def eval_patch(p,t):
    near=vtkImplicitPolyDataDistance();near.SetInput(polydata(p,t))
    rows=[];allDist=[];allErr=[]
    for k,r in enumerate(held):
        z=zrender(p,t,r['yaw'],r['pitch']);other=occluders[k];pred=np.isfinite(z)&(~np.isfinite(other)|(z>other+1e-5))
        gt=(r['part']==2)&r['m'];inter=pred&gt;union=pred|gt
        y,x=np.unravel_index(np.flatnonzero(gt),gt.shape);ix=np.random.default_rng(460+k).choice(len(x),min(256,len(x)),replace=False);x=x[ix];y=y[ix]
        mat,d=basis(r['yaw'],r['pitch']);q=(x+.5-320)[:,None]*mat[0,:3]+(y+.5-320)[:,None]*mat[1,:3]+r['depth'][y,x,None]*d
        dist=np.array([abs(near.EvaluateFunction(v))/scale*1000 for v in q]);allDist.extend(dist.tolist());err=(z[inter]-r['depth'][inter])/scale*1000;allErr.extend(err.tolist())
        rows.append(dict(yaw=r['yaw'],pitch=r['pitch'],gtVisiblePixels=int(gt.sum()),candidateVisiblePixels=int(pred.sum()),common=int(inter.sum()),semanticIoU=float(np.sum(inter)/np.sum(union))if union.any()else None,trueCoverage=float(np.sum(inter)/np.sum(gt))if gt.any()else None,depthMAEMm=float(np.mean(abs(err)))if len(err)else None,depthBiasMm=float(err.mean())if len(err)else None,directedVisibleNearestP95Mm=float(np.quantile(dist,.95))if len(dist)else None))
    return dict(summary={k:float(np.mean([r[k]for r in rows if r[k]is not None])) for k in ['semanticIoU','trueCoverage','depthMAEMm','depthBiasMm']},visibleGTNearestMm=dict(samples=len(allDist),mean=float(np.mean(allDist)),p95=float(np.quantile(allDist,.95))),commonDepthGlobalMeanAbsMm=float(np.mean(abs(np.array(allErr))))if allErr else None,perView=rows)
report={'scope':'Private only. Actual HJT Face_Eye observed 2D front-chart domain, independently generated Delaunay vertices+connectivity. Direct true depth is oracle exercise; correspondence-oracle 2D variant uses NO depth-target value in objective but true-depth backprojection provides matching identity, not real inference from RGB. Candidate patch only, source surrounding components used as fixed real held occlusion evaluation scaffold, not included candidate. Missing views/hidden source skull not falsely counted.','sourceSHA':receipt['source_sha256'],'chartFrontMaskBBox':bbox.tolist(),'trainingAngles':[r['yaw']for r in train],'held':[(q['yaw'],q['pitch'])for q in held],'fitParameters':{'smoothLambda':2.0,'ridge':.08,'robustTransitionPx':4.,'iterations':6,'zBounds':'accepted observed training z min/max + 8px, same for depth and 2D oracle correspondence'},'models':{}}
def run(name,xy,F,z,extra):
    p=np.c_[xy,z];p,t,h=glb_roundtrip(D/(name+'.glb'),p,F,scale)
    v=eval_patch(p,t);r={'actual':topology(p,t),'sha':h,'held':v,**extra};report['models'][name]=r
    print(name,r['actual'],v['summary'],v['visibleGTNearestMm'],flush=True)
    (D/'private-semantic-chart-results.json').write_text(json.dumps(report,indent=2))
for h in [16,8]:
    xy,F,tri,good,lookup,src=make_chart(h);n=len(xy);B,Z,U,S,stats=build_observations(tri,good,lookup,n)
    z0=float(np.median(front['depth'][front['part']==2]));low,high=float(Z.min()-8),float(Z.max()+8);L=smooth(F,n)
    extra=dict(angularTrainingObservationCounts=stats,chart=src,observedZRangePx=[low,high])
    run(f'chart-{h}-flat',xy,F,np.full(n,z0),extra)
    z,hist=solve(B,Z,z0,L,low,high);run(f'chart-{h}-depth-oracle',xy,F,z,{**extra,'fitMADPx':hist})
    if h==16:
        nz=abs(S)>.05;Q=B[nz].multiply(S[nz,None]);z,hist=solve(Q,U[nz],z0,L,low,high)
        run('chart-16-2D-oracle-correspondence',xy,F,z,{**extra,'train2DRows':int(nz.sum()),'fitMADPx':hist})
