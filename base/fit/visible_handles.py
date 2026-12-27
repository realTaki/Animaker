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
    if len(size)!=2 or not np.isfinite([head_pixels,target_pixels,*size,*anchor,cross_fraction,contrast]).all() or min(head_pixels,target_pixels,*size)<=0: raise ValueError('Invalid registered image scale')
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
    labels,count=nd.label(mask)
    if not count:return None
    areas=np.bincount(labels.ravel())[1:];largest=areas.argmax()
    if areas[largest]<=min_pixels:return None
    y,x=np.where(labels==largest+1);end=int(y.max())
    return [int(round(x[y>=end-1].mean())),end]

def edge_peaks(under,limits,prominence=2.2,distance=3):
    lo,hi=limits; valid=under[lo:hi];edge=np.where(valid.any(0),lo+valid.argmax(0),hi-2)
    edge=nd.median_filter(edge,size=3)
    x,info=signal.find_peaks(edge,prominence=prominence,distance=distance)
    return [(int(i),int(edge[i]),float(v)) for i,v in zip(x,info['prominences'])]

def assign_visible(tips,peaks,eligible,*,scale,reject=.94,peak_weight=.024):
    scale=np.asarray(scale,dtype=float)
    if scale.shape!=(2,) or not np.isfinite(scale).all() or np.any(scale<=0):raise ValueError('Positive XY search radii required')
    visible=[(i,v) for i,v in enumerate(tips) if v is not None];n=len(visible);p=len(peaks)
    if not n or not p:return {}
    cost=np.full((n,p+n),1e4)
    for i,(_,old) in enumerate(visible):
        cost[i,p+i]=reject
        for j,(x,y,pr) in enumerate(peaks):
            delta=(np.array([x,y])-old)/np.asarray(scale)
            if max(abs(delta))<=1 and eligible(x,y):cost[i,j]=np.linalg.norm(delta)-peak_weight*min(8,pr)
    rows,cols=linear_sum_assignment(cost);out={}
    for i,j in zip(rows,cols):
        if j>=p:continue
        key,old=visible[i];x,y,_=peaks[j]
        out[key]=dict(modelPx=old,referencePx=[x,y],confidence=round(float(np.clip(1-cost[i,j],.2,1)),4))
    return out
