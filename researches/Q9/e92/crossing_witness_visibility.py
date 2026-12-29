"""Opaque orthographic *strict-contact segment* visibility, not a collision solver.

Use existing posed_glb, strict_crossing_gate and render_views.Camera. Exact
triangle face-pair IDs must already be qualified by the strict gate. This adds
intersection segment endpoints, continuous projected occluder intervals, and
sampled exact-ray frontmost owner witnesses. No raster estimate of hidden depth,
no shape fitting, no source layering inference, no transparent materials or
perspective. Numerical geometric qualification is limited to supplied views.
"""
import numpy as np

# Same strict_edge bary/t thresholds as strict_crossing_gate.penetrating.
STRICT_EPS=1e-5
BARY_NUM=1e-9
RAY_NUM_M=1e-7
PARAM_NUM=1e-12


def strict_segments(points, faces, pairs):
    """Recover intersection segment endpoints from two strict-crossing triangles.
    `pairs` are global face IDs. The strict Moller--Trumbore test is reproduced
    to verify every input pair; inclusive segment/triangle intersections also
    recover endpoints lying on an edge. Return per-pair qualified flag and
    maximum point/plane error. Incomplete or uncertain segments abstain.
    """
    p=np.asarray(points,float); f=np.asarray(faces,int); k=np.asarray(pairs,int)
    if p.ndim!=2 or p.shape[1]!=3 or f.ndim!=2 or f.shape[1]!=3 or k.ndim!=2 or k.shape[1]!=2 or not np.isfinite(p).all():
        raise ValueError('Finite posed triangles and Nx2 strict face IDs required')
    if not len(k) or f.min()<0 or f.max()>=len(p) or k.min()<0 or k.max()>=len(f) or (k[:,0]==k[:,1]).any():
        raise ValueError('Nonempty, distinct, in-range strict face IDs required')
    n=len(k); A=p[f[k[:,0]]]; B=p[f[k[:,1]]]; hits=np.full((n,6,3),np.nan); sure=np.zeros((n,6),bool)
    for side,(a,b) in enumerate(((A,B),(B,A))):
        e1=b[:,1]-b[:,0]; e2=b[:,2]-b[:,0]
        for j in range(3):
            o=a[:,j]; ray=a[:,(j+1)%3]-o; h=np.cross(ray,e2); det=np.einsum('ij,ij->i',e1,h)
            scale=np.linalg.norm(e1,axis=1)*np.linalg.norm(ray,axis=1)*np.linalg.norm(e2,axis=1)
            ok=(scale>0)&(np.abs(det)>scale*1e-9); inv=np.divide(1.,det,out=np.zeros_like(det),where=ok)
            s=o-b[:,0]; u=inv*np.einsum('ij,ij->i',s,h); q=np.cross(s,e1)
            v=inv*np.einsum('ij,ij->i',ray,q); t=inv*np.einsum('ij,ij->i',e2,q)
            strict=ok&(u>STRICT_EPS)&(v>STRICT_EPS)&(u+v<1-STRICT_EPS)&(t>STRICT_EPS)&(t<1-STRICT_EPS)
            inclusive=ok&(u>=-BARY_NUM)&(v>=-BARY_NUM)&(u+v<=1+BARY_NUM)&(t>=-BARY_NUM)&(t<=1+BARY_NUM)
            sure[:,3*side+j]=strict; hits[inclusive,3*side+j]=o[inclusive]+t[inclusive,None]*ray[inclusive]
    # Exact gate-positive input must have at least one strict interior edge hit.
    if not sure.any(1).all(): raise ValueError('A supplied pair is not strict-positive on these posed triangles')
    seg=np.full((n,2,3),np.nan); qualify=np.zeros(n,bool);errors=np.full(n,np.nan)
    for i,row in enumerate(hits):
        a=row[np.isfinite(row).all(1)]
        if len(a)<2:continue
        d=np.linalg.norm(a[:,None]-a[None,:],axis=2);j,l=np.unravel_index(d.argmax(),d.shape)
        if d[j,l]<=1e-10:continue
        q=a[[j,l]]; err=0.;valid=True
        for tri in (A[i],B[i]):
            e=tri[1]-tri[0];g=tri[2]-tri[0];normal=np.cross(e,g);ln=np.linalg.norm(normal)
            den=(e@e)*(g@g)-(e@g)**2
            if ln<=0 or den<=0:valid=False;break
            w=q-tri[0];err=max(err,float(np.max(np.abs(w@(normal/ln)))))
            u=((g@g)*(w@e)-(e@g)*(w@g))/den;v=((e@e)*(w@g)-(e@g)*(w@e))/den
            if np.min(u)<-1e-7 or np.min(v)<-1e-7 or np.max(u+v)>1+1e-7:valid=False
        if not valid or err>RAY_NUM_M:continue
        seg[i]=q;qualify[i]=True;errors[i]=err
    return seg,qualify,{'strictHitCounts':sure.sum(1),'inclusiveHitCounts':np.isfinite(hits).all(2).sum(1),'maxPlaneResidualM':errors}


def constrain(lo,hi,a,b,minimum):
    """Intersect vector of parameter intervals with a+(b-a)t>=minimum."""
    d=b-a;flat=abs(d)<1e-15;c=np.divide(minimum-a,d,out=np.zeros_like(d),where=~flat)
    lo=np.where(d>1e-15,np.maximum(lo,c),lo);hi=np.where(d< -1e-15,np.minimum(hi,c),hi)
    lo=np.where(flat&(a<minimum),np.inf,lo)
    return lo,hi


def merged(lo,hi):
    """Union closed intervals. Tiny numerical shared-edge joins only."""
    result=[]
    for a,b in sorted(zip(lo,hi)):
        if not np.isfinite([a,b]).all() or b<a:continue
        if result and a<=result[-1][1]+PARAM_NUM:result[-1][1]=max(result[-1][1],float(b))
        else:result.append([float(a),float(b)])
    return result


def complement(intervals,start,end):
    p=start;out=[]
    for a,b in intervals:
        if a>p+PARAM_NUM:out.append((p,a))
        p=max(p,b)
    if p<end-PARAM_NUM:out.append((p,end))
    return out


class OpaqueOrthographicView:
    """Exact projected-triangle depth for a fixed existing orthographic Camera.
    The caller must have qualified *all* active occluders as opaque and provided
    the same front-face policy as the native viewer. Screen-space bins are
    conservative broad phase only. No assumption about pixel-centre visibility.
    `cover_margin_m` is a conservative geometric occluder gap; a missing proof
    is unknown rather than a visible or covered vote. Context is actual native
    geometry only, distinct from source image correspondence.
    """
    def __init__(self, points,faces,owner,camera,one_sided,*,cover_margin_m=.00025,tile_px=16):
        if camera.distance is not None:raise ValueError('Orthographic camera required; no perspective linearization')
        if not np.isfinite(cover_margin_m) or cover_margin_m<=RAY_NUM_M or not isinstance(tile_px,int) or tile_px<1:raise ValueError('Explicit positive cover margin and tile size required')
        self.cam=camera;self.h,self.w=camera.size;self.margin=cover_margin_m;self.tile=tile_px
        self.owner=np.asarray(owner,int);self.tr=camera(np.asarray(points,float))[np.asarray(faces,int)]
        if not np.isfinite(self.tr).all():raise ValueError('Nonfinite projected geometry')
        self.min=self.tr[:,:,:2].min(1);self.max=self.tr[:,:,:2].max(1)
        self.a=self.tr[:,0];self.e=self.tr[:,1]-self.a;self.f=self.tr[:,2]-self.a
        self.area=self.e[:,0]*self.f[:,1]-self.e[:,1]*self.f[:,0]
        active=(abs(self.area)>1e-12)&((self.area<0)|~np.broadcast_to(np.asarray(one_sided,bool),len(self.tr)))
        active&=(self.max>=0).all(1)&(self.min<=[self.w,self.h]).all(1)
        self.active=active;self.bins={};nx=(self.w-1)//tile_px;ny=(self.h-1)//tile_px
        for i in np.flatnonzero(active):
            a=np.clip(np.floor(self.min[i]/tile_px).astype(int),0,[nx,ny]);b=np.clip(np.floor(self.max[i]/tile_px).astype(int),0,[nx,ny])
            for x in range(a[0],b[0]+1):
                for y in range(a[1],b[1]+1):self.bins.setdefault((x,y),[]).append(int(i))
        self.bins={k:np.asarray(v,int)for k,v in self.bins.items()}
        self.nx,self.ny=nx,ny

    def bary(self,ids,point):
        q=point[:2]-self.a[ids,:2];e=self.e[ids];f=self.f[ids];den=self.area[ids]
        v=(q[:,0]*f[:,1]-q[:,1]*f[:,0])/den;w=(e[:,0]*q[:,1]-e[:,1]*q[:,0])/den
        return np.column_stack((1-v-w,v,w))

    def report(self,segment,face_pair):
        """Point witness if frontmost crossing owner; whole-segment proof of
        coverage in a supplied in-frame view; otherwise explicit abstention.
        The crossing segment can be physically unsafe even if all views cover it.
        """
        if np.asarray(segment).shape!=(2,3) or not np.isfinite(segment).all():return {'state':'unknown_segment'}
        xy=self.cam(np.asarray(segment,float));p,q=xy
        # Clip parameter to frame without extrapolating or treating offscreen as hidden.
        low=np.array([0.]);high=np.array([1.]);
        for j,M in ((0,self.w),(1,self.h)):
            low,high=constrain(low,high,np.array([p[j]]),np.array([q[j]]),0.)
            low,high=constrain(low,high,np.array([M-p[j]]),np.array([M-q[j]]),1e-9)
        start,end=float(low[0]),float(high[0]);full=start<=PARAM_NUM and end>=1-PARAM_NUM
        if not(np.isfinite(start)and start<=end):return {'state':'unknown_out_of_frame'}
        a=p+(q-p)*start;b=p+(q-p)*end;lo2=np.minimum(a[:2],b[:2]);hi2=np.maximum(a[:2],b[:2]);o0=np.clip(np.floor(lo2/self.tile).astype(int),0,[self.nx,self.ny]);o1=np.clip(np.floor(hi2/self.tile).astype(int),0,[self.nx,self.ny]);bins=[self.bins[(x,y)]for x in range(o0[0],o1[0]+1)for y in range(o0[1],o1[1]+1)if(x,y)in self.bins]
        if not bins:return {'state':'unknown_no_foreground_support'}
        ids=np.unique(np.concatenate(bins));ids=ids[((self.min[ids]<=hi2+1e-9)&(self.max[ids]>=lo2-1e-9)).all(1)]
        if not len(ids):return {'state':'unknown_no_foreground_support'}
        w0,w1=self.bary(ids,p),self.bary(ids,q)
        lo=np.full(len(ids),start);hi=np.full(len(ids),end)
        for j in range(3):lo,hi=constrain(lo,hi,w0[:,j],w1[:,j],-BARY_NUM)
        good=hi>=lo;ids,w0,w1,lo,hi=ids[good],w0[good],w1[good],lo[good],hi[good]
        if not len(ids):return {'state':'unknown_no_foreground_support'}
        d0=(w0*self.tr[ids,:,2]).sum(1)-p[2];d1=(w1*self.tr[ids,:,2]).sum(1)-q[2]
        a,b=constrain(lo,hi,d0,d1,self.margin);covered=merged(a,b)
        if full and covered and covered[0][0]<=PARAM_NUM and covered[-1][1]>=1-PARAM_NUM and len(covered)==1:
            at=.5;live=(lo<=at+PARAM_NUM)&(hi>=at-PARAM_NUM);rank=np.where(live,d0+(d1-d0)*at,-np.inf);best=int(rank.argmax())
            return {'state':'covered','blocker_owner':int(self.owner[ids[best]]),'blocker_gap_m':float(rank[best])}
        # Exposed intervals: not behind any front face by numerical ray tolerance.
        # A frontmost exact test at an interior parameter sample still has to
        # qualify against *all* other active opaque triangles and owner ties.
        bl,bh=constrain(lo,hi,d0,d1,RAY_NUM_M);clear=complement(merged(bl,bh),start,end)
        pair=np.asarray(face_pair,int);target=np.isin(ids,pair);owners=np.unique(self.owner[pair]);possible=[]
        for u,v in clear:
            for j in np.flatnonzero(target):
                s=max(u,lo[j]);e=min(v,hi[j]);
                if e-s>PARAM_NUM:possible.append((e-s,s,e))
        for _,s,e in sorted(possible,reverse=True):
            for at in ((s+e)*.5,s+(e-s)*.25,s+(e-s)*.75):
                live=(lo<=at+PARAM_NUM)&(hi>=at-PARAM_NUM);rank=np.where(live,d0+(d1-d0)*at,-np.inf);front=float(rank.max());
                if not np.isfinite(front) or front>RAY_NUM_M:continue
                tied=live&(front-rank<=RAY_NUM_M);qualified=target&tied&(abs(rank)<=RAY_NUM_M)
                if not qualified.any() or not np.isin(self.owner[ids[tied]],owners).all():continue
                i=int(np.min(ids[tied]));proj=p+(q-p)*at
                return {'state':'exposed','t':float(at),'projected_xy_px':proj[:2].tolist(),'nearest_gap_m':front,'front_owner':int(self.owner[i]),'front_face':i,'tied_owner_ids':np.unique(self.owner[ids[tied]]).tolist(),'crossing_face_at_ray':int(np.min(ids[qualified]))}
        if not full:return {'state':'unknown_partial_frame'}
        return {'state':'unknown_depth_or_owner'}
