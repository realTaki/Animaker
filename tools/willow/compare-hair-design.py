"""Approximate visible-outline comparison to the *inferred* four-view sheet.
Uses one display scale and crown anchor per view, not a fitted camera or
exact ground-truth projection. Source pixels and renders stay outside Git.
"""
from pathlib import Path
import sys,json,hashlib,numpy as np
from scipy.ndimage import binary_erosion,binary_fill_holes
from PIL import Image,ImageDraw,ImageFont
root=Path(__file__).resolve().parents[2];ref=Path(sys.argv[1]);frames=Path(sys.argv[2]);out=Path(sys.argv[3]);o=json.loads((root/'scratch/willow/profile/hair-observed.json').read_text())
assert hashlib.sha256(ref.read_bytes()).hexdigest()==o['sourceSHA256'],'Expected exact authorized source design, not a different prompt result'
source=Image.open(ref).convert('RGB').resize(tuple(k*2 for k in o['referenceSize']),Image.Resampling.LANCZOS);scale=o['commonDisplayScale'];x0,y0=o['modelCrown'];font=lambda n:ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',n)
board=Image.new('RGB',(1560,1215),'#f4eee3');d=ImageDraw.Draw(board);label=sys.argv[4] if len(sys.argv)>4 else 'MODEL';d.text((25,20),'WILLOW  /  SECONDARY DESIGN OUTLINE vs ACTUAL '+label,font=font(29),fill='#473d33');d.text((25,60),'Orange: visible reference samples   •   Teal: actual imported silhouette   •   Crown alignment, one common head-height scale',font=font(16),fill='#6a6055');d.text((25,86),'Approximate views and inferred sheet; occluded reference hair is not scored. Original film still has priority.',font=font(17),fill='#6a6055')
for i,v in enumerate(o['views']):
 crop=tuple(v['crop']);refc=source.crop(tuple(k*2 for k in crop));cx,cy=v['crown'];cx-=crop[0];cy-=crop[1];model=Image.open(frames/f'hair-{v["yaw"]}.png').convert('RGBA');assert model.size==tuple(o['modelReviewSize'])
 # Display transform from common physical orthographic camera frame to the
 # secondary reference crown anchor. Only a uniform scale and translation.
 inv=(1/(2*scale),0,x0-cx/scale,0,1/(2*scale),y0-cy/scale)
 mapped=model.transform(refc.size,Image.Transform.AFFINE,inv,resample=Image.Resampling.BICUBIC)
 a=np.asarray(mapped.getchannel('A'))>128;edge=a&~binary_erosion(a,iterations=1);base=np.asarray(refc).copy();base[edge]=[0,137,126];overlay=Image.fromarray(base);od=ImageDraw.Draw(overlay)
 for path in v['visibleOuter']:od.line([(2*(p[0]-crop[0]),2*(p[1]-crop[1])) for p in path],fill='#d77b30',width=3,joint='curve')
 col=5+390*i;d.text((col+12,115),v['label'],font=font(23),fill='#473d33');board.paste(overlay,(col,148));
 neutral=Image.new('RGB',mapped.size,'#eae5d8');neutral.paste(mapped,(0,0),mapped);board.paste(neutral,(col,680))
board.save(out,quality=94)
