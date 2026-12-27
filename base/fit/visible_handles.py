"""Off-line raster observations for *visible* semantic mesh handles.
Only affine translation and a shared isotropic scale. Make the registration
once on the source or baseline, never fit a separate one for each candidate.
Functions do not know any character, palette, camera angle or file layout.
"""
from __future__ import annotations
import numpy as np
from PIL import Image
from scipy import ndimage as nd,signal
from scipy.optimize import linear_sum_assignment

def registered_box(image, head_pixels, target_pixels, anchor, size, *, cross_fraction=.23, contrast=30):
    a=np.asarray(image.convert('RGB'),dtype=float); h,w=a.shape[:2]
    if (len(size)!=2 or len(anchor)!=2 or not all(isinstance(v,(int,np.integer)) and v>0 for v in size)
        or not np.isfinite([head_pixels,target_pixels,*anchor,cross_fraction,contrast]).all()
        or min(head_pixels,target_pixels,contrast)<=0 or not 0<=cross_fraction<=1):
        raise ValueError('Invalid registered image geometry or foreground contrast')
    fg=np.linalg.norm(a-a[:3].mean((0,1)),axis=2)>contrast
    rows=np.where(fg[:,w//4:3*w//4].sum(1)>3)[0]
    if not len(rows):raise ValueError('No foreground crown found')
    top=int(rows[0]); row=int(top+cross_fraction*head_pixels)
    if not 0<=row<h:raise ValueError('Crown registration lies outside frame')
    xs=np.flatnonzero(fg[row])
    if not len(xs):raise ValueError('Missing crown cross-section')
    k=head_pixels/target_pixels;return (size,(k,0,(xs[0]+xs[-1])/2-anchor[0]*k,0,k,top-anchor[1]*k))

def read_box(image,box):
    size,affine=box
    return np.asarray(image.convert('RGB').transform(size,Image.Transform.AFFINE,affine,Image.Resampling.NEAREST),dtype='i2')

def tip_from_mask(mask,min_pixels=15):
    mask=np.asarray(mask)
    if mask.ndim!=2 or not mask.size or not np.isfinite(mask).all() or not isinstance(min_pixels,(int,np.integer)) or min_pixels<0:
        raise ValueError('Expected a finite 2D semantic mask and nonnegative size threshold')
    labels,count=nd.label(mask)
    if not count:return None
    areas=np.bincount(labels.ravel())[1:];largest=areas.argmax()
    if areas[largest]<=min_pixels:return None
    y,x=np.where(labels==largest+1);end=int(y.max())
    return [int(round(x[y>=end-1].mean())),end]

def edge_peaks(under,limits,prominence=2.2,distance=3):
    m=np.asarray(under)
    lo,hi=limits
    if m.ndim!=2 or not m.size or not np.isfinite(m).all() or not (0<=lo<hi<=m.shape[0]) or not np.isfinite(prominence) or prominence<0 or int(distance)!=distance or distance<1:raise ValueError('Invalid edge mask or peak-search bounds')
    strip=m[lo:hi].astype(bool);supported=strip.any(0)
    starts=np.flatnonzero(supported & ~np.r_[False,supported[:-1]])
    ends=np.flatnonzero(supported & ~np.r_[supported[1:],False])+1
    peaks=[]
    for start,end in zip(starts,ends):
        if end-start<3:continue
        # Missing columns are not a zero/deeply recessed surface. Never allow
        # interpolation, median filtering or prominence to bridge an occlusion.
        edge=nd.median_filter(lo+strip[:,start:end].argmax(0),size=3,mode="nearest")
        x,info=signal.find_peaks(edge,prominence=prominence,distance=distance)
        peaks.extend((int(start+i),int(edge[i]),float(v)) for i,v in zip(x,info['prominences']))
    return peaks

def assign_visible(tips,peaks,eligible,*,scale,reject=.94,peak_weight=.024):
    scale=np.asarray(scale,dtype=float)
    if scale.shape!=(2,) or not np.isfinite(scale).all() or np.any(scale<=0):raise ValueError('Positive XY search radii required')
    if not np.isfinite([reject,peak_weight]).all() or reject<=0 or peak_weight<0:raise ValueError('Invalid rejection cost or peak weight')
    unique={}
    for x,y,pr in peaks:
        if not np.isfinite([x,y,pr]).all() or pr<0:raise ValueError('Invalid reference peak')
        key=(x,y);unique[key]=max(unique.get(key,0.),pr)
    peaks=[(x,y,pr) for (x,y),pr in unique.items()]
    if any(v is not None and (np.asarray(v).shape!=(2,) or not np.isfinite(v).all()) for v in tips):raise ValueError('Invalid projected handle')
    visible=[(i,v) for i,v in enumerate(tips) if v is not None];n=len(visible);p=len(peaks)
    if not n or not p:return {}
    cost=np.full((n,p+n),np.inf)
    for i,(_,old) in enumerate(visible):
        cost[i,p+i]=reject
        for j,(x,y,pr) in enumerate(peaks):
            delta=(np.array([x,y])-old)/np.asarray(scale)
            if max(abs(delta))<=1 and eligible(x,y):
                value=np.linalg.norm(delta)-peak_weight*min(8,pr)
                if value<reject:cost[i,j]=value
    rows,cols=linear_sum_assignment(cost);out={}
    for i,j in zip(rows,cols):
        if j>=p or cost[i,j]>=reject:continue
        key,old=visible[i];x,y,_=peaks[j]
        out[key]=dict(modelPx=old,referencePx=[x,y],confidence=round(float(np.clip(1-cost[i,j],.2,1)),4))
    return out
