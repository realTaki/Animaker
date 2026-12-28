"""Freeze actual source crops, same crown-only registered camera and deterministic masks."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
from scipy import ndimage as ndi
from PIL import Image
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def largest(m):
    l,n=ndi.label(m);c=np.bincount(l.ravel());c[0]=0;return l==np.argmax(c)
def main():
    p=argparse.ArgumentParser();p.add_argument('--study',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    d=a.study/'native-face-template'
    cams=json.load(open(a.study/'registered-cameras.json'))['frames'];cams['40']=json.load(open(d/'hrnet-f040-camera.json'))
    rows=[]
    for i,f in enumerate([0,40]):
        source=a.study/'source'/'crop-f000.png' if f==0 else d/'source-f040.png'
        rgb=Image.open(source).convert('RGB');q=np.asarray(rgb).astype(int);assert rgb.size==(310,360)
        bg=np.median(np.concatenate([q[:10].reshape(-1,3),q[:,:5].reshape(-1,3)]),0)
        m=largest(np.abs(q-bg).max(2)>10);m=largest(ndi.binary_fill_holes(ndi.binary_closing(m,iterations=1)))
        skin=(q[:,:,0]-q[:,:,1]>11)&(q[:,:,0]-q[:,:,2]>18)&(q[:,:,0]>150);skin=largest(ndi.binary_fill_holes(ndi.binary_closing(skin,iterations=2)))
        if f==0:assert np.array_equal(m,np.asarray(Image.open(a.study/'source'/'whole-f000.png'))>128);assert np.array_equal(skin,np.asarray(Image.open(a.study/'source'/'skin-f000.png'))>128)
        # Exact source pixels preserved in central original crop, 25 px neutral square padding.
        padded=Image.new('RGB',(360,360),tuple(np.rint(bg).astype(np.uint8)));padded.paste(rgb,(25,0))
        file=a.output/f'source-f{f:03d}-padded.png';padded.save(file)
        mask=np.zeros((360,360),bool);mask[:,25:335]=m;sk=np.zeros((360,360),bool);sk[:,25:335]=skin
        mp=a.output/f'whole-f{f:03d}.png';sp=a.output/f'skin-f{f:03d}.png';Image.fromarray(mask.astype(np.uint8)*255).save(mp);Image.fromarray(sk.astype(np.uint8)*255).save(sp)
        c=cams[str(f)];c={k:c[k] for k in ('yaw','centerX','centerY','crownTopRow')};c['centerX']+=25;c['width']=c['height']=360;c['pxPerH']=264
        rows.append(dict(frame=f,source_crop_sha256=sha(source),padded_source_sha256=sha(file),source_file=file.name,source_mask_sha256=sha(mp),source_skin_sha256=sha(sp),camera=c,foreground_pixels=int(mask.sum()),skin_pixels=int(sk.sum())))
    (a.output/'receipt.json').write_text(json.dumps(dict(source_video_sha256="3704afe9090198e4706e040338104d42416a4579e2a8ede9308501d397c630b6",scope="Actual existing source video crops, unchanged original 310x360 pixels in centered 360x360 square, deterministic segmentation from existing recipe; approximate camera, not known true 3D",rows=rows),indent=2)+'\n')
    print(json.dumps(rows,indent=2))
if __name__=='__main__':main()
