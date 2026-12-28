from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import json
D=Path(__file__).resolve().parents[1]/'dist';O=D.parent/'observations'
r=json.loads((D/'evaluation.json').read_text())
font=lambda n,b=False:ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-'+('Bold' if b else 'Regular')+'.ttf',n)
bg=(30,37,50);fg=(245,247,250);muted=(191,206,222);accent=(247,124,92);good=(157,222,192)
W=1560;B=Image.new('RGB',(W,1445),bg);d=ImageDraw.Draw(B)
d.text((20,17),'Willow | Reseat one independently authored lock root',font=font(36,True),fill=fg)
d.text((20,65),'Original G42: U3 root fan passes through R1. G43: one root point reseated to the anterior parent surface.',font=font(25),fill=muted)
d.text((20,99),'Target crosses 32 -> 0 | all interlayer 88 -> 56 | self 18 unchanged | head 0 | same 29 clumps / 18,216 triangles',font=font(23,True),fill=good)
d.text((20,131),'Local visible spike disappears, but one new >90-degree face turn remains: 7/8 numeric gates, reject candidate.',font=font(23),fill=accent)
SW,SH=295,374
base=Image.open(D/'actual-G42-current-crossings.png').convert('RGB');cand=Image.open(D/'actual-G43-current-crossings.png').convert('RGB')
src=Image.open(O/'body-f599-crop.png').convert('RGB')
ss=.002*SH/.92;ox=SW/2-230*ss;oy=SH/2-(1.789-1.475)*SH/.92-53*ss
p=Image.new('RGB',(SW,SH),(210,210,208));p.paste(src.resize((round(src.width*ss),round(src.height*ss))),(round(ox),round(oy)))
q=[SW/2-.205*SH/.92,SH/2-(1.416-1.475)*SH/.92];context=[p,base.crop((3*SW,2*SH,4*SW,3*SH)),cand.crop((3*SW,2*SH,4*SW,3*SH))]
labels=['Source f599, nominal rear','G42 whole hair, rear clay','G43 whole hair, rear clay']
for j,(im,label) in enumerate(zip(context,labels)):
 x=20+j*332;y=178;d.text((x,y),label,font=font(19,True),fill=fg)
 im=im.copy();a=ImageDraw.Draw(im);a.rectangle((q[0]-16,q[1]-15,q[0]+16,q[1]+15),outline=accent,width=2)
 B.paste(im,(x,y+28))
x=1010;y=178;d.text((x,y),'Source detail (observation, not 3D truth)',font=font(18,True),fill=fg)
src_crop=src.crop((100,215,155,270)).resize((220,220),Image.Resampling.BICUBIC)
B.paste(src_crop,(x,y+28))
d.text((x+235,y+33),'Original source',font=font(19,True),fill=fg)
d.text((x+235,y+61),'continuous lock',font=font(19),fill=muted)
d.text((x+235,y+87),'overlap, no',font=font(19),fill=muted)
d.text((x+235,y+113),'protruding spur.',font=font(19),fill=muted)
d.text((x,y+267),'Root shift: 20.84 mm',font=font(22,True),fill=fg)
d.text((x,y+300),'Parent gap: 8.57 mm -> 0.005 mm',font=font(22),fill=muted)
d.text((x,y+331),'8 silhouette comparisons: min IoU 0.99997',font=font(18),fill=muted)
d.text((x,y+358),'Same source rear and both side metrics.',font=font(18),fill=muted)
local=Image.open(D/'actual-root-local.png').convert('RGB')
ow,oh=340,430;pw,ph=244,309
yt=600
for j,yaw in enumerate([90,135,180]):
 x=20+j*510;d.text((x,yt),f'Yaw {yaw} degrees | baseline / reseated',font=font(21,True),fill=fg)
 for arm in (0,1):
  c=j+arm*3;im=local.crop((c*ow,oh,(c+1)*ow,oh*2)).resize((pw,ph),Image.Resampling.LANCZOS)
  if arm==0:
   a=ImageDraw.Draw(im);a.ellipse((112,125,153,163),outline=accent,width=3)
  B.paste(im,(x+arm*(pw+4),yt+31))
  d.text((x+arm*(pw+4)+6,yt+31+ph-24),'G42' if arm==0 else 'G43',font=font(19,True),fill=fg,stroke_width=2,stroke_fill=(40,46,55))
yt=972
d.text((20,yt),'Actual pair isolation: R1 outer wave (ochre), U3 underlayer (blue)',font=font(25,True),fill=fg)
for j,yaw in enumerate([90,135,180]):
 x=20+j*510
 for arm in (0,1):
  c=j+arm*3;im=local.crop((c*ow,oh*3,(c+1)*ow,oh*4)).resize((pw,ph),Image.Resampling.LANCZOS)
  if arm==0:
   a=ImageDraw.Draw(im);a.ellipse((112,125,153,163),outline=accent,width=3)
  B.paste(im,(x+arm*(pw+4),yt+36))
d.text((20,1343),'All other 9,165 positions and all indices, UVs, textures and original head remain exact.',font=font(23,True),fill=fg)
d.text((20,1381),'Cap-to-strip turn p95 143.41 -> 103.61 degrees, one new >90-degree edge; next method must make attachment transition smooth.',font=font(20),fill=muted)
B.save(D/'root-seat-actual-board.jpg',quality=93,optimize=True)
