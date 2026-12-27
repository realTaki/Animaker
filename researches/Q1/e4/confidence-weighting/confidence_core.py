"""Fixed volume confidence ablation. Only observed masks/cameras enter fitting."""
import numpy as np
from scipy import ndimage
S=128
HEIGHT=90
THRESH=.75

def registration(front):
    yy,xx=np.nonzero(front)
    if len(yy)<100: raise ValueError("insufficient front foreground")
    return HEIGHT/(yy.max()-yy.min()+1), (yy.min()+yy.max()+1)/2-front.shape[0]/2

def normalize(mask, reg, pitch=0.):
    scale, vertical=reg
    cy=mask.shape[0]/2+vertical*np.cos(np.deg2rad(pitch))
    cx=mask.shape[1]/2
    # coordinates are pixel centres; use inverse nearest source pixel
    coord=(np.arange(S)+.5-S/2)/scale
    y=np.floor(cy+coord).astype(int);x=np.floor(cx+coord).astype(int)
    out=np.zeros((S,S),bool); valid_y=(y>=0)&(y<mask.shape[0]);valid_x=(x>=0)&(x<mask.shape[1])
    out[np.ix_(valid_y,valid_x)]=mask[np.ix_(y[valid_y],x[valid_x])]
    if out.any() and (out[0].any() or out[-1].any() or out[:,0].any() or out[:,-1].any()):
        raise ValueError("foreground clipped by shared projection")
    return out

def basis(yaw,pitch):
    a,b=np.deg2rad([yaw,pitch]);r=np.array([np.cos(a),0,np.sin(a)])
    f=np.array([np.sin(a)*np.cos(b),np.sin(b),-np.cos(a)*np.cos(b)])
    u=np.cross(r,f)
    return np.stack([r,u,f])

def shift_x(mask,dx):
    if dx==0: return mask
    out=np.zeros_like(mask)
    if dx>0: out[:,dx:]=mask[:,:-dx]
    else: out[:,:dx]=mask[:,-dx:]
    return out

def iou(a,b):
    u=np.count_nonzero(a|b)
    return float(np.count_nonzero(a&b)/u) if u else 1.

def votes(masks,yaws,dxs,weights,threshold=.75):
    # World axes x,y(vertical),z. Lattice cell centers at i+.5-S/2.
    v=np.arange(S)+.5-S/2
    xx,zz=np.meshgrid(v,v,indexing='ij')
    yy=np.floor(S/2-v).astype(int)
    if len(masks)!=len(yaws) or len(masks)!=len(dxs) or len(masks)!=len(weights):raise ValueError("view count mismatch")
    if not all(m.shape==(S,S) and m.dtype==bool for m in masks):raise ValueError("mask shape/type")
    weights=np.asarray(weights,float)
    if not np.isfinite(weights).all() or np.any(weights<0) or weights.sum()<=0:raise ValueError("invalid weights")
    if not 0<threshold<=1:raise ValueError("invalid threshold")
    accum=np.zeros((S,S,S),np.float32)
    for m,a,dx,w in zip(masks,yaws,dxs,weights):
        if not w:continue
        ar=np.deg2rad(a)
        u=np.floor(S/2+xx*np.cos(ar)+zz*np.sin(ar)+dx).astype(int)
        valid=(u>=0)&(u<S)
        sample=m[yy[None,:,None],np.clip(u,0,S-1)[:,None,:]]&valid[:,None,:]
        accum+=np.float32(w)*sample
    return accum>=np.float32(threshold*weights.sum()-1e-6)

def project(occ,yaw,pitch=0.):
    # World index from output (row, column, depth step), camera-space depth interval covers cube diagonal.
    r,u,f=basis(yaw,pitch)
    ndepth=int(np.ceil(np.sqrt(3)*S*2))+2
    transform=np.stack([-u,r,.5*f],axis=1)
    offset=np.array([S/2-.5]*3)+transform@np.array([.5-S/2,.5-S/2,.5-ndepth/2])
    # Nearest cell lookup. mode grid-constant handles outermost cell half-bounds.
    arr=ndimage.affine_transform(occ,transform,offset=offset,output_shape=(S,S,ndepth),
                                order=0,mode='grid-constant',cval=False,prefilter=False)
    return arr.any(2)

def assess(masks,yaws):
    rows=[]
    for i,(mask,nominal) in enumerate(zip(masks,yaws)):
        others=[j for j in range(len(masks)) if j!=i]
        occ=votes([masks[j] for j in others],[yaws[j] for j in others],[0]*len(others),[1]*len(others))
        baseline=iou(mask,project(occ,nominal))
        candidates=[(baseline,0,0)]
        if i:
            for delta in [-12,-8,-4,0,4,8,12]:
                proj=project(occ,nominal+delta)
                for dx in range(-4,5):
                    candidates.append((iou(mask,shift_x(proj,dx)),delta,dx))
        q,d,dx=max(candidates,key=lambda t:(t[0],-abs(t[1]),-abs(t[2]),-t[1],-t[2]))
        proposed=(q,d,dx)
        if q-baseline<.02: q,d,dx=baseline,0,0
        w=max(.20,float(np.exp(-((1-q)/.20)**2)))
        rows.append(dict(nominal_yaw=nominal,baseline_iou=baseline,proposed_iou=proposed[0],
                         proposed_yaw_delta=proposed[1],proposed_dx=proposed[2],estimated_yaw=nominal+d,
                         dx=dx,quality=q,weight=w))
    return rows

def score(target,pred):
    inter=np.count_nonzero(target&pred);fp=np.count_nonzero(pred&~target);fn=np.count_nonzero(target&~pred)
    a=np.count_nonzero(target);b=np.count_nonzero(pred)
    def edge(m):return m&~ndimage.binary_erosion(m)
    ea,eb=edge(target),edge(pred)
    dist=None
    if ea.any() and eb.any():
        da=ndimage.distance_transform_edt(~ea);db=ndimage.distance_transform_edt(~eb)
        dist=float(.5*(da[eb].mean()+db[ea].mean()))
    return dict(iou=iou(target,pred),foreground=int(a),predicted=int(b),
                false_positive_over_target=float(fp/a) if a else None,false_negative_over_target=float(fn/a) if a else None,
                contour_mean_px=dist)
