"""Source-neutral render and frozen silhouette-error overlays; no mesh export."""
from pathlib import Path
import json,hashlib
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from confidence_core import S,normalize,project
from source_capture import source,render,HELD
D=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def draw():
    receipt=json.loads((D/'evaluation/result.json').read_text())
    freeze=json.loads((D/'candidate-freeze.json').read_text())
    assert all(sha(D/k)==v for k,v in freeze['files'].items())
    p,f,scale,_=source();reg=receipt['source_registration']
    # Display one camera from each of the four independent held antipodal axes; no score changes.
    indices=[0,1,2,3];units=4;W=260;h=244;head=99
    out=Image.new('RGB',(W*units,h*5+head),(248,248,250));d=ImageDraw.Draw(out)
    big=ImageFont.truetype('DejaVuSans.ttf',19);sm=ImageFont.truetype('DejaVuSans.ttf',14)
    d.text((8,4),'Barbara hair-only: actual source and frozen silhouette error',font=big,fill=(20,25,42))
    d.text((8,31),'Lavender = correct foreground; orange = excess; cyan = missing. Real clay source; occupancy projection, not retopology.',font=sm,fill=(38,42,57))
    d.text((8,51),'Known source cameras (yaw / elevation); same registration for every method. Boundary-band relaxation vs hard veto.',font=sm,fill=(38,42,57))
    d.text((8,73),f"Held strict / global / local / band IoU: " + " / ".join(f"{receipt['held'][k]['mean_iou']:.3f}" for k in ['strict','uniform75','local75','band75'])+f" · Boundary tradeoff gate: {receipt['passed']}",font=sm,fill=(38,42,57))
    candidates={a:np.load(D/'candidates'/f'{a}.npz')['occupancy'] for a in ['strict','uniform75','local75','band75']}
    for col,i in enumerate(indices):
        a,b=HELD[i];mask,rgb=render(p,f,scale,a,b)
        assert hashlib.sha256(np.ascontiguousarray(mask).tobytes()).hexdigest()==receipt['held_mask_sha256'][i]
        # Same single scale and vertical offset as exact normalized test mask, no per-view registration.
        s,v=reg;cx=rgb.shape[1]/2;cy=rgb.shape[0]/2+v*np.cos(np.deg2rad(b))
        # Render source RGB directly at the display dimensions using the same projection field.
        w=218; factor=S/(s*w)
        source_view=Image.fromarray(rgb).transform((w,w),Image.Transform.AFFINE,
                    (factor,0,cx-S/(2*s),0,factor,cy-S/(2*s)),
                    resample=Image.Resampling.BILINEAR,fillcolor=(240,240,240))
        target=normalize(mask,reg,b)
        xy=(col*W+20,head+24)
        out.paste(source_view,xy)
        d.text((col*W+8,head+2),f'{a:g}° / {b:g}° actual source',font=sm,fill=(30,35,48))
        for j,k in enumerate(['strict','uniform75','local75','band75'],1):
            pred=project(candidates[k],a,b);im=np.full((S,S,3),240,np.uint8)
            im[pred&target]=[146,132,188];im[pred&~target]=[237,119,54];im[target&~pred]=[45,176,200]
            score=receipt['held'][k]['views'][i]['iou']
            yy=head+j*h
            out.paste(Image.fromarray(im).resize((218,218),Image.Resampling.NEAREST),(col*W+20,yy+24))
            label={'strict':'Strict','uniform75':'Global 75%','local75':'Hard axis 75%','band75':'Band axis 75%'}[k]
            d.text((col*W+8,yy+2),f'{label}: IoU {score:.3f}',font=sm,fill=(30,35,48))
    out.save(D/'evaluation/actual-held-comparison.jpg',quality=91)
if __name__=='__main__':draw()
