"""Only the specified generated training pixels enter fit preparation."""
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from confidence_core import normalize,registration
from configuration import paths, sha
INPUTS=paths()
SETS={
 "face_shell":dict(path=INPUTS['face_generated'],shape=(2,4),panels=[0,1,2,4,5,7],yaws=[0,45,90,180,225,315]),
 "tail":dict(path=INPUTS['tail_generated'],shape=(2,2),panels=[0,1,2,3],yaws=[0,45,90,135]),
}

def tile(image,nrows,ncols,i):
    h,w=image.shape[:2];r,c=divmod(i,ncols)
    return image[r*h//nrows:(r+1)*h//nrows,c*w//ncols:(c+1)*w//ncols].copy()

def segment(rgb):
    lab=cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB).astype(np.float64)
    h,w=lab.shape[:2];rim_width=max(4,int(.01*min(h,w)))
    rim=np.concatenate([lab[:rim_width].reshape(-1,3),lab[-rim_width:].reshape(-1,3),lab[:, :rim_width].reshape(-1,3),lab[:, -rim_width:].reshape(-1,3)])
    bg=np.median(rim,axis=0);d=np.linalg.norm(lab-bg,axis=-1)
    threshold=max(12.,float(np.percentile(np.linalg.norm(rim-bg,axis=-1),98))+3.)
    m=(d>threshold).astype(np.uint8)
    n,ids,stats,_=cv2.connectedComponentsWithStats(m,connectivity=8)
    if n<2:raise ValueError('no foreground')
    areas=stats[1:,cv2.CC_STAT_AREA]
    m=np.isin(ids,np.flatnonzero(areas>=max(100,.15*areas.max()))+1)
    if m.sum()<100 or m[0].any() or m[-1].any() or m[:,0].any() or m[:,-1].any():
        raise ValueError('insufficient or clipped raw foreground')
    return m

def generated_training(cfg):
    expected={INPUTS['face_generated']:'c499edaa3e95936c402fca1e0a6c2ec69d36e482d24d82aa61e32766bcc9cf16', INPUTS['tail_generated']:'e6dd0aea0f8dbe737127beafaa4b6e8234d1e1af42a432e4417f624293de4322'}
    if sha(cfg['path'])!=expected[cfg['path']]: raise ValueError('Generated sheet SHA mismatch')
    rgb=np.asarray(Image.open(cfg['path']).convert('RGB'))
    masks=[segment(tile(rgb,*cfg['shape'],i)) for i in cfg['panels']]
    reg=registration(masks[0])
    return [normalize(m,reg) for m in masks],reg
