"""Detailed source-vs-real-render overlay at already calibrated observed angles.
No independent registration, warp, missing-angle inference, or feature retouch.
"""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from scipy import ndimage
import argparse,json,numpy as np,subprocess,io
p=argparse.ArgumentParser();p.add_argument('video',type=Path);p.add_argument('calibration',type=Path);p.add_argument('render_dir',type=Path);p.add_argument('out',type=Path);p.add_argument('--candidate',default='semantic-full');p.add_argument('--frames',nargs='+',type=int,default=[44,86,90]);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
d=json.loads(a.calibration.read_text());cfg=d['config'];V={v['frame']:v for v in d['fit']+d['holdout']};font=lambda s:ImageFont.truetype('DejaVuSans.ttf',s)
frames=a.frames;size=460;head=cfg['head_height_px'];step=1.75*head/size;cx,cy=cfg['image_center'];cy+=.235*head;left=cx-.875*head;top=cy-.875*head
# Identical crop in both source and render, independent of perceived fit.
xy=(int((120-left)/step),int((345-top)/step),int((615-left)/step),int((695-top)/step))
def raw(n):
 b=subprocess.check_output(['ffmpeg','-v','error','-i',str(a.video),'-map','0:v:0','-vf',f'select=eq(n\\,{n})','-frames:v','1','-threads','1','-f','image2pipe','-vcodec','png','-'])
 return Image.open(io.BytesIO(b)).convert('RGB').transform((size,size),Image.Transform.AFFINE,(step,0,left,0,step,top),Image.Resampling.BICUBIC,fillcolor=(237,232,226))
def edge(im):
 a=np.asarray(im).astype(float);r,g,b=a.transpose(2,0,1);gray=.299*r+.587*g+.114*b
 # Skin boundary + genuinely dark marks (ink/irises), not fabricated
 # semantic landmarks or lines drawn on derived images.
 skin=(r-g>12)&(r-b>19)&(r>150)
 skin=ndimage.binary_closing(skin,iterations=1);boundary=skin^ndimage.binary_erosion(skin,iterations=1)
 dark=(gray<152)&(ndimage.maximum_filter(gray,size=5)-gray>19)&ndimage.binary_dilation(skin,iterations=3)
 return boundary|dark
W=350;H=round(W*(xy[3]-xy[1])/(xy[2]-xy[0]));out=Image.new('RGB',(len(frames)*(W+8)+12,3*(H+37)+85),'#f6f2ef');D=ImageDraw.Draw(out);D.text((10,7),'Observed camera close-ups / actual ear and mouth outlines',font=font(19),fill='#292637');D.text((10,32),'Rows: original source · real semantic mesh · source magenta / model cyan',font=font(13),fill='#625a69');D.text((10,49),'Same calibrated framing. +15°–70° has no reliable raw source and is not inferred.',font=font(12),fill='#625a69')
for i,n in enumerate(frames):
 v=V[n];r=raw(n).crop(xy);m=Image.open(a.render_dir/f'{a.candidate}-{n}.png').convert('RGB').crop(xy);ar=np.asarray(r).astype(float);ghost=ar*.40+255*.60
 ref,mod=edge(r),edge(m)
 # Small pixel-width blend remains a raster evidence layer, not deformation.
 ref=ndimage.binary_dilation(ref,iterations=1);mod=ndimage.binary_dilation(mod,iterations=1)
 ghost[ref]=ghost[ref]*.30+np.array([199,44,131])*.70;ghost[mod]=ghost[mod]*.30+np.array([0,144,169])*.70
 ims=[r,m,Image.fromarray(np.uint8(np.clip(ghost,0,255)))]
 x=8+i*(W+8);D.text((x+3,69),f"#{n} · {n/cfg['fps']:.2f}s · calibrated {v['yaw_deg']:+.1f}°",font=font(13),fill='#292637')
 for j,im in enumerate(ims):out.paste(im.resize((W,H),Image.Resampling.LANCZOS),(x,87+j*(H+37)))
 for j,l in enumerate(['RAW SOURCE','ACTUAL MODEL','DARK MARK + SKIN EDGE OVERLAY']):D.text((x+3,87+j*(H+37)+H+3),l,font=font(12),fill='#625a69')
out.save(a.out/'observed-feature-overlays.jpg',quality=95)
