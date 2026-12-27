"""Fit Pilot's fixed, welded nasal rest against its external companion normal study.
The front normal colours are an illustration, not measured normals. Shape is
bounded by the original side colour silhouette. The 26° view is not read.
Input geometric-normal and semantic PNGs must use the before GLB in its rest pose.
Run as python -m reference.pilot.calibration.fit_nasal_rest --help.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates,gaussian_filter,binary_erosion
from scipy.optimize import least_squares
from PIL import Image
from scratch.pilot.adapters.fit.fit_subdivision import subdivision_matrix
from base.fit.visible_handles import registered_box
from base.qa.topology_gate import GLB
from .score_temporal_wrap import AUTHOR,register

def normal(arr):
    n=gaussian_filter(arr.astype(float)/127.5-1,(1.25,1.25,0))
    return n/np.maximum(.001,np.linalg.norm(n,axis=2,keepdims=True))

def fit(design,study,before,cage,frames,passes):
    def art(a,want_normal=False):
        l=AUTHOR[a]
        with Image.open(design) as s, Image.open(study) as n:
            if s.size!=n.size or s.size!=(2000,1125):
                raise ValueError('Expected the original paired uncropped 2000x1125 sheets')
            window=(l,177,l+485,840); original=s.crop(window)
            return register(n.crop(window) if want_normal else original,322,original)
    def raster(kind,a):
        with Image.open(frames/f'dressed-{a}.png') as base:
            if base.size!=(480,520):raise ValueError('Expected 480x520 fixed-camera baseline')
            if kind is None:return register(base,382,base)
            with Image.open(passes/f'{kind}-{a}.png') as inp:
                if inp.size!=base.size:raise ValueError('Depth/normal pass does not match baseline')
                return register(inp,382,base)
    g=GLB(before);m=g.sample('Face',0);P=np.array(m['pos'])*1000;F=np.array(m['idx']).reshape(-1,3)
    Q=json.loads(cage.read_text());V=np.array(Q['vertices'])*1000;faces=Q['faces']
    stencil,quads,_=subdivision_matrix(len(V),faces)
    triangle_order=quads[:,[0,1,2,0,2,3]].reshape(-1,3)
    # Production currently uses the same canonical vertex IDs and two triangles
    # per quad. Reject unrelated bindings instead of fitting by index accident.
    if len(P)!=stencil.shape[0] or not np.array_equal(F,triangle_order):
        raise ValueError('Require the matching one-level welded Pilot quad GLB')
    def pin(radius):
     anchors=set(sum([sum(v,[]) for k,v in Q['loops'].items() if not k.startswith('Nasal')],[]))
     for _ in range(radius): anchors|=set(i for f in faces if set(f)&anchors for i in f)
     return anchors
    pins=pin(1);x,y,z=V.T
    # All observations come from the actual paired front and profile source,
    # with the authored normals treated as a *soft* shape cue rather than measured depth.
    e=lambda cx,cy,sx,sy:np.exp(-.5*((x-cx)/sx)**2-.5*((y-cy)/sy)**2)
    ctr=np.stack([e(0,yy,sx,sy) for yy,sx,sy in [(1485,8,5),(1494,8,6),(1502,9,7),(1511,10,7),(1520,11,8)]],1)
    side=np.stack([(x/9.)**2*e(0,yy,9,sy) for yy,sy in [(1490,8),(1502,8),(1514,9)]],1)
    vert=e(0,1497,10,12);basis=np.column_stack([vert,ctr,side])
    # Tight compact support and semantic pins extend to the entire CC one-ring.
    step=lambda a,b,t:np.clip((t-a)/(b-a),0,1)**2*(3-2*np.clip((t-a)/(b-a),0,1))
    mask=(1-step(18,25,abs(x)))*step(1480,1488,y)*(1-step(1524,1534,y))*step(76,82,z);mask[list(pins)]=0;basis*=mask[:,None];fine=stencil@basis
    npar=basis.shape[1]; B=np.zeros((len(P),3,npar));B[:,1,0]=fine[:,0];B[:,2,1:]=fine[:,1:]
    # Only moving faces and their one-ring need recomputing; include unchanged
    # adjacent faces in the vertex normals. Static head rig scales uniformly here.
    vv=np.flatnonzero((abs(P[:,0])<25)&(P[:,1]>1480)&(P[:,1]<1536)&(P[:,2]>75));ff=np.flatnonzero(np.isin(F,vv).any(1))
    ix=np.unique(F[ff]);f=np.searchsorted(ix,F[ff]);p=P[ix];field=B[ix]
    def unit(a):return a/np.maximum(1e-12,np.linalg.norm(a,axis=-1,keepdims=True))
    def normals(p):
     t=p[f];fn=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);ns=np.stack([np.bincount(f.ravel(),weights=np.repeat(fn[:,k],3),minlength=len(p)) for k in range(3)],1);return unit(ns)
    def skin(a):
     rr,gg,bb=a.transpose(2,0,1);return (rr>gg+6)&(rr>170)&(gg>125)&(abs(gg-bb)<75)
    o,src,rndr,ids=art(0),art(0,True),raster(0,0),raster(2,0);T=normal(src);R=normal(rndr);C=binary_erosion(skin(o)&(ids[:,:,0]>195)&(ids[:,:,1]<60),iterations=2)
    def xf(a):return registered_box(Image.open(frames/f'dressed-{a}.png'),382,412,(246,8),(492,502))[1]
    x0=xf(0);s0=xf(90)
    def proj(p,ang,mat):
     x,y,z=p.T; yy=260-(1446+1.12*(y-1446)-1554)*520/340
     xx=240+(1.12*x if ang==0 else -1.12*(z+6))*520/340
     return np.column_stack([(xx-mat[2])/mat[0],(yy-mat[5])/mat[4]])
    def sample(im,xy):return np.column_stack([map_coordinates(im[:,:,k],xy[:,::-1].T,order=1,mode='nearest') for k in range(3)])
    # Every sample follows a physical corner, omitting occluded / non-skin samples,
    # outlying high-contrast unsupported UVs and raster-boundary artifacts.
    uv=proj(p,0,x0);n0=normals(p);rgb=sample(R,uv);ij=np.rint(uv).astype(int);ok=(abs(p[:,0])<19)&(p[:,1]>1484)&(p[:,1]<1529)&(n0[:,2]>.38)&C[ij[:,1],ij[:,0]]&((rgb*n0).sum(1)>.985)
    sel=np.flatnonzero(ok)
    if len(sel)<100:raise ValueError("Too little common front skin/normals or incorrect camera registration")
    key=np.round(uv[sel]/6.).astype(int);_,i,ct=np.unique(key,axis=0,return_inverse=True,return_counts=True);weight=np.sqrt(1/ct[i]);print('normal samples',len(sel),'bins',len(ct),'raw real alignment meddot',np.median((rgb*n0).sum(1)[sel]))
    # Fixed front/profile registration. Isolate the shape from a common whole-face
    # offset measured only on the unaffected lower face. Do not move the cameras.
    r,m=art(90),raster(None,90)
    def outline(im,row):
     w=im[row,:165].astype(float);bg=np.median(im[row-2:row+3,:45].reshape(-1,3),0);q=np.linalg.norm(w-bg,axis=1)>32
     return int(np.flatnonzero(q&np.roll(q,1)&np.roll(q,2)&(np.arange(len(q))>48))[0]-2)
    rows=np.arange(284,345,3);old=np.array([outline(m,h) for h in rows]);src=np.array([outline(r,h) for h in rows]);off=np.median([outline(m,h)-outline(r,h) for h in range(352,393,3)])
    wanted=np.clip(src-old+off,-4,4);pixToMm=x0[0]*340/520/1.12
    def support(pp):
     # Exact tip envelope in each physical horizontal plane of the real triangles.
     q=proj(pp,90,s0);t=q[f];low=t[:,:,1].min(1);high=t[:,:,1].max(1);out=[]
     for row in rows:
      ts=t[(low<=row)&(high>=row)];a=ts;b=np.roll(a,1,axis=1);w=(row-a[:,:,1])/(b[:,:,1]-a[:,:,1]+1e-15);u=a[:,:,0]+w*(b[:,:,0]-a[:,:,0]);out.append(np.min(np.where((w>=0)&(w<=1),u,np.inf)))
     return np.array(out)
    b0=support(p);offs=rgb[sel]-n0[sel]
    def comp(coeff):
     q=p+np.einsum('nck,k->nc',field,coeff);nn=unit(normals(q)[sel]+offs);tt=sample(T,proj(q[sel],0,x0));d=nn-tt
     # Front soft normal residual vs protected source silhouette separate. No
     # target-side per-feature warp; robust loss and prior limit uncertain views.
     return np.r_[(d*weight[:,None]*12.0).ravel(),(support(q)-b0-wanted)*2.6,coeff/1.60]
    r=least_squares(comp,np.r_[-1.0,np.zeros(npar-1)],bounds=(np.r_[-2.8,np.full(npar-1,-2.8)],np.r_[0.,np.full(npar-1,2.8)]),loss='soft_l1',f_scale=1.25,xtol=2e-7,ftol=2e-7,max_nfev=90)
    if not r.success:raise RuntimeError(r.message)
    a=r.x;dd=np.column_stack([np.zeros(len(V)),basis[:,0]*a[0],basis[:,1:]@a[1:]]);gain=min(1.,3.4/max(1e-12,np.linalg.norm(dd,axis=1).max()));dd*=gain;a*=gain
    active=np.max(abs(dd),axis=1)>.0002
    cfg={'coordinateFrame':'mm in neutral indexed head; rows are control ID, dy, dz. Level-one Catmull–Clark transfers the physical sculpt to the skin.','sourceEvidence':'0 degree companion normal study (soft) and registered +90 original colour silhouette; non-nasal lower-face offset is measured once only to separate whole-head placement. 26 degrees held out. Semantic eye/ear/oral rings plus full adjacent faces pinned.','offsetsMm':[[int(i),round(float(dd[i,1]),5),round(float(dd[i,2]),5)] for i in np.flatnonzero(active)]}
    return cfg

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ["design","study","before","cage","frames","passes","output"]:parser.add_argument(k,type=Path)
    a=parser.parse_args();cfg=fit(a.design,a.study,a.before,a.cage,a.frames,a.passes)
    a.output.write_text(json.dumps(cfg,indent=2)+"\n")
