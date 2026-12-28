"""Profile validation from foreground and painted-iris semantic masks. A shared
scale comes from the neutral front view; never warp anatomical landmarks.
Left and right are independent measurements of one physical optical seat."""
import numpy as np
from scipy import ndimage as ndi

def profile_anchors(silhouette, iris, crown_y, head_height, nose_direction, nose_band=(.66,.79), eye_band=(.53,.70)):
    fg=np.asarray(silhouette,dtype=bool); eye=np.asarray(iris,dtype=bool).copy()
    if fg.shape!=eye.shape or fg.ndim!=2 or head_height<=0 or nose_direction not in (-1,1):raise ValueError('Profile mask, direction or scale')
    def interval(band):return slice(max(0,int(crown_y+head_height*band[0])),min(fg.shape[0],int(crown_y+head_height*band[1])))
    allowed=np.zeros_like(eye);allowed[interval(eye_band)]=True;eye&=allowed&fg
    ids,n=ndi.label(eye);counts=np.bincount(ids.ravel())[1:]
    if not n or not counts.any():raise ValueError('No iris component; use a reviewed mask')
    y,x=np.where(ids==np.argmax(counts)+1)
    ns=interval(nose_band);ny,nx=np.where(fg[ns]);ny=ny+ns.start
    if not len(nx):raise ValueError('No profile contour in nose band')
    tip=nx.min() if nose_direction==-1 else nx.max();nose=[float(tip),float(np.median(ny[nx==tip]))]
    center=[float(x.mean()),float(y.mean())]
    return {'tipXY':nose,'irisXY':center,'distanceH':(nose[0]-center[0])*nose_direction/head_height,'irisWidthH':float(np.ptp(x)+1)/head_height,'irisArea':int(len(x)),'headHeight':float(head_height)}
