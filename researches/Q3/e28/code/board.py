"""Private real held source/A/B evidence, do not publish. Original and derived source-specific visuals private."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import json
D=Path(__file__).parent;E=D/'evaluation-private';x=json.load(open(D/'result.json'));views=[0,1,4,5];labels=['actual source','A independent ordinary sweep','B segmented relative shared flow'];W,H=260,260;b=Image.new('RGB',(4*W,90+6*(H+23)),(247,244,238));d=ImageDraw.Draw(b);font=lambda n:ImageFont.load_default(size=n);d.text((10,5),'Private Miry actual four return locks | B mixed/negative, both physical reject',font=font(20),fill='#263746');d.text((10,34),'Actual source / independent A / shared-relative B, unseen cameras. Native shape+owner evidence; no source or derived images for public.',font=font(13),fill='#263746')
for j,i in enumerate(views):
 h=x['arms']['A']['held'][i];d.text((j*W+6,65),f'{h["yaw"]} deg / {h["pitch"]:+} tilt',font=font(14),fill='#263746')
 for row,(arm,mode)in enumerate([(a,m)for m in ('clay','owner')for a in ('source','A','B')]):
  q=Image.open(E/f'{arm}-{i}-{mode}.png').convert('RGB').resize((W,H),Image.Resampling.LANCZOS);b.paste(q,(j*W,90+row*(H+23)+23))
  if j==0:d.text((8,90+row*(H+23)+3),labels[('source','A','B').index(arm)]+' | '+mode,font=font(13),fill='#263746')
b.save(D/'private-held-source-A-B.jpg',quality=94,subsampling=0)
# compact wire/clay private detail for actual source physical group only.
W=300;H=280;z=Image.new('RGB',(3*W,85+2*(H+26)),(247,244,238));d=ImageDraw.Draw(z);d.text((7,6),'Actual held source/arm native geometry',font=font(23),fill='#263746');d.text((7,39),'225° native real triangles, all three same fixed camera.',font=font(14),fill='#263746')
for j,a in enumerate(('source','A','B')):
 d.text((j*W+5,64),labels[j],font=font(15),fill='#263746')
 for i,m in enumerate(('clay','wire')):
  im=Image.open(E/f'{a}-1-{m}.png').convert('RGB').resize((H,H),Image.Resampling.LANCZOS);z.paste(im,(j*W+(W-H)//2,85+i*(H+26)+26))
z.save(D/'private-held-native-wire.jpg',quality=94,subsampling=0)
