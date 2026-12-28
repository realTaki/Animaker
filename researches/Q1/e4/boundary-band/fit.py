"""Fit only generated observed masks; source geometry and held are not inputs."""
import hashlib,json,time
from pathlib import Path
import numpy as np
from PIL import Image
import cv2
from confidence_core import registration,normalize
from boundary_band import reconstruct
D=Path(__file__).parent

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def split(img,i):
    h,w=img.shape[:2];r,c=divmod(i,4)
    return img[r*h//2:(r+1)*h//2,c*w//4:(c+1)*w//4]
def segment(rgb):
    lab=cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB).astype(np.float64);h,w=lab.shape[:2]
    rim_width=max(4,int(.01*min(h,w)))
    rim=np.concatenate([lab[:rim_width].reshape(-1,3),lab[-rim_width:].reshape(-1,3),lab[:,:rim_width].reshape(-1,3),lab[:,-rim_width:].reshape(-1,3)])
    bg=np.median(rim,axis=0);d=np.linalg.norm(lab-bg,axis=-1)
    threshold=max(12.,float(np.percentile(np.linalg.norm(rim-bg,axis=-1),98))+3.)
    m=(d>threshold).astype(np.uint8);n,ids,stats,_=cv2.connectedComponentsWithStats(m,connectivity=8)
    if n<2:raise ValueError('no foreground')
    a=stats[1:,cv2.CC_STAT_AREA];m=np.isin(ids,np.flatnonzero(a>=max(100,.02*a.max()))+1)
    if m.sum()<100 or m[0].any() or m[-1].any() or m[:,0].any() or m[:,-1].any():
        raise ValueError('insufficient or raw cropped foreground')
    return m
def main():
    start=time.perf_counter()
    g=json.loads((D/'generation-receipt.json').read_text());imgp=D/'generated-sheet.png'
    assert g['generated_sha256']==sha(imgp)
    img=np.asarray(Image.open(imgp).convert('RGB'));raw=[segment(split(img,i))for i in range(8)]
    reg=registration(raw[0]);masks=[normalize(m,reg)for m in raw]
    arms,diag=reconstruct(masks);out={}
    for name,occ in arms.items():
        p=D/'candidates'/f'{name}.npz';np.savez_compressed(p,occupancy=occ)
        out[name]={'voxel_count':int(occ.sum()),'sha256':sha(p)}
    rec={'input_sha256':sha(imgp),'generated_shape':list(img.shape),'registration':reg,'foreground_per_view':[int(m.sum()) for m in masks],
         'pairs':diag,'arms':out,'local_excluded_from_uniform':int((arms['uniform75']&~arms['local75']).sum()),'band_added_over_local':int((arms['band75']&~arms['local75']).sum()),
         'local_added_over_strict':int((arms['local75']&~arms['strict']).sum()),'elapsed_sec':time.perf_counter()-start}
    with (D/'candidates/fit-receipt.json').open('x')as f:json.dump(rec,f,indent=1,allow_nan=False)
if __name__=='__main__':main()
