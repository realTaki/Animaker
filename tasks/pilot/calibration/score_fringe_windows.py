"""Compare the visible forehead openings using a *baseline* hair-ID window.

No optical fit or manual correction per image. Takes matched source frames and
two sets of true colour renders in the same fixed camera. Counts are approximate
colour-segmented areas at 201px head height, not independent video samples.
"""
from pathlib import Path
import argparse,json,sys
import numpy as np
from PIL import Image
from scipy import ndimage
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from reference.pilot.calibration.measure_fringe import STATIONS,box
from base.fit.visible_handles import read_box

def rgb(im,transform):
    size,affine=transform
    return np.asarray(im.convert('RGB').transform(size,Image.Transform.AFFINE,affine,Image.Resampling.BICUBIC),dtype=np.int16)

def skin(rgb):
    r,g,b=rgb.transpose(2,0,1)
    return ndimage.binary_closing((r>150)&(r>g+6)&(g>b+1))

def support(semantic,rows=(77,128)):
    r,g,_=semantic.transpose(2,0,1)
    # Green .2, red leaf / 8: occlusion is resolved by the scene's true depth.
    leaves=np.rint(r/(255/8)).astype(int)
    inside=(abs(g-51)<=4)&(leaves>=1)&(leaves<=7)
    mask=np.zeros(inside.shape,dtype=bool)
    for y in range(*rows):
        xs=np.flatnonzero(inside[y])
        if len(xs)>4:mask[y,xs.min():xs.max()+1]=True
    if not mask.any():raise ValueError('No baseline fringe span in registered region')
    return mask

def score(ref,before,after,parts):
    roi=support(parts);target=skin(ref)
    def count(x):
        obs=skin(x);extra=int((roi&obs&~target).sum());missing=int((roi&~obs&target).sum())
        return dict(exposed=int((roi&obs).sum()),exclusiveOr=extra+missing,extra=extra,missing=missing)
    return dict(support=int(roi.sum()),target=int((roi&target).sum()),before=count(before),after=count(after))

def run(frames,baseline,parts,candidate,art=None):
    out={}
    for yaw,f in {**STATIONS,90:31}.items():
        filename=f'{yaw}.png'
        with Image.open(baseline/filename) as old, Image.open(parts/filename) as ids, Image.open(candidate/filename) as new:
            if ids.size!=old.size or new.size!=old.size:raise ValueError('Expected identical model frame size')
            cam=box(old,391)
            oldpic=rgb(old,cam); newpic=rgb(new,cam);labels=read_box(ids,cam)
        with Image.open(frames/f'{f:03d}.png') as ref:
            out[str(yaw)]=score(rgb(ref,box(ref,511)),oldpic,newpic,labels)
        if art is not None and yaw in (0,32):
            with Image.open(art) as ref:
                x=45 if yaw==0 else 1460
                ref=ref.crop((x,177,x+505,695))
                out[f'drawing:{yaw}']=score(rgb(ref,box(ref,322 if yaw==0 else 321)),oldpic,newpic,labels)
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('frames','baseline','parts','candidate','output'):p.add_argument(arg,type=Path)
    p.add_argument('--original-bust-sheet',type=Path,dest='art')
    a=p.parse_args();a.output.write_text(json.dumps(run(a.frames,a.baseline,a.parts,a.candidate,a.art),indent=2)+'\n')
