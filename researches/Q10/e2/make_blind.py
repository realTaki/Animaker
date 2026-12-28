from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import json,hashlib,random
from experiment import ARMS
D=Path(__file__).parent;R=D/'run';out=D/'blind';out.mkdir(exist_ok=True)
rng=random.Random(20261227)
def font(n,b=False):return ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans'+('-Bold' if b else '-Regular')+'.ttf',n)
f=font(16);h=font(20,True);maps={};rows=[]
for role in ['Willow','Manju']:
 order=ARMS.copy();rng.shuffle(order);maps[role]=dict(zip(['K','L','M','N'],order))
 for yaw in [0,45,90,-45]:
  board=Image.new('RGB',(4*190+70,4*190+74),'#f4f6fa');d=ImageDraw.Draw(board)
  d.text((8,8),f'{role} · yaw {yaw:+}° · identical geometry and camera',font=h,fill='#172d3f')
  for x,label in enumerate(maps[role]):
   d.text((72+x*190,42),label,font=h,fill='#172d3f')
   for y,light in enumerate([0,45,90,135]):
    arm=maps[role][label];src=R/'renders'/f'{role}-{arm}-yaw{yaw}-light{light}.png'
    board.paste(Image.open(src).resize((185,185),Image.Resampling.NEAREST),(72+x*190,72+y*190))
    if x==0:d.text((3,135+y*190),f'{light}°',font=f,fill='#172d3f')
  q=out/f'{role}-yaw{yaw}.png';board.save(q,compress_level=7)
  rows.append({'board':q.name,'sha256':hashlib.sha256(q.read_bytes()).hexdigest()})
(out/'roster.json').write_text(json.dumps({'scope':'actual primary skin on same original bare geometry; two-tone diagnostic; other parts use material base colors only; no cast shadow or complete model material evaluation. Columns anonymous, rows indicated world light azimuth. Give pair/role preference, local nose/jaw form readability and shadow fragment/drawbacks per row, all four views equally; abstention allowed. Do not infer which treatment from expected method.','boards':rows},indent=2))
(D/'blind-labels-private.json').write_text(json.dumps(maps,indent=2))
print(rows)
