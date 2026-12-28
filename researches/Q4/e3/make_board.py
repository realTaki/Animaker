from pathlib import Path
import argparse,hashlib,json
from PIL import Image,ImageDraw,ImageFont
p=argparse.ArgumentParser();p.add_argument('--reference',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
d=a.out; cfg=json.loads((Path(__file__).parent/'config.json').read_text());r=json.loads((d/'result.json').read_text());native=json.loads((d/'blender-refined/receipt.json').read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(a.reference)==cfg['reference_sha256']
for row in native['arms'].values():
 for v in row['renders']: assert sha(d/'blender-refined'/v['file'])==v['sha256']
ref=Image.open(a.reference).convert('RGB')
W,H=1840,804; im=Image.new('RGB',(W,H),'#f4f5f6'); dr=ImageDraw.Draw(im)
def font(n): return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',n)
def ts(x,y,t,n=20,color='#263247'):dr.text((x,y),t,font=font(n),fill=color)
ts(34,16,'Pilot | Oral modularity and real jaw motion',32)
ts(35,60,'Generated design crops (approximate size)  /  Native Blender 4.3.2 renders of actual R194-derived GLBs',19)
tile=230; x0=118; step=243; rows=[138,400]
cols=[('Target neutral','ref',0),('Target full','ref',2),('A: original full','A',2),('C: hinge rest','C',0),('C: hinge full','C',2),('D: wider rest','D',0),('D: wider full','D',2)]
for i,(label,arm,fr) in enumerate(cols):
 x=x0+i*step; ts(x,105,label,18)
 for j,y in enumerate(rows):
  if arm=='ref':
   pan=fr+3*j; cx,cy=cfg['reference_mouth_component_center'][pan]; cx+=512*fr;cy+=512*j
   pic=ref.crop((cx-94,cy-94,cx+94,cy+94))
  else: pic=Image.open(d/'blender-refined'/f'{arm}-w{fr}-v{j}.png').convert('RGB')
  im.paste(pic.resize((tile,tile),Image.Resampling.LANCZOS),(x,y))
ts(18,216,'Front',17);ts(18,464,'Oblique',17)
ts(118,650,'Matched small motion: C has rigid hinge radius; both B and C max 206 oral/head crossings. C 5/8.',23,'#a32337')
ts(118,687,'Wider D: 26.75 mm aperture vs ~29.18 mm target; components visible at full open, but 440 crossings. D 9/11.',22,'#a32337')
ts(118,724,'Appearance remains rejected: rectangular cavity, exposed teeth at rest, and simplified tongue/arches. No full-role promotion.',18)
im.save(d/'actual-oral-comparison.jpg',quality=93,subsampling=0)
