from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import json
D=Path(__file__).resolve().parent;E=D/'evaluation-private';r=json.load(open(E/'result-private.json'))
fo=lambda n:ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',n)
S=240;cols=[(0,'clay'),(2,'clay'),(4,'clay'),(4,'wire'),(4,'context-clay')]
im=Image.new('RGB',(S*5+120,S*3+125),'#f7f4ef');d=ImageDraw.Draw(im);d.text((10,7),'PRIVATE | native twin-tail member: observed section support',font=fo(32),fill='#233b4e');d.text((10,49),'Actual source and both frozen 580T candidates | same held cameras | full assembly remains rejected',font=fo(20),fill='#414c56')
for j,(i,mode) in enumerate(cols):d.text((120+j*S,81),f'{r["held_native_views"][i][0]:.1f} deg {mode}',font=fo(17),fill='#344959')
for i,k in enumerate(['source','A','B']):
 y=110+i*S;row=r['actual_arms'][k];d.text((10,y+15),{'source':'Native','A':'A ellipse','B':'B support'}[k],font=fo(19),fill='#243f52')
 d.text((10,y+48),f'Cross {row["strict_context_pairs"]}',font=fo(15),fill='#9c3c46')
 if k!='source':d.text((10,y+72),f'RMS {row["surface"]["bidirectional_RMS_mm"]:.2f}mm',font=fo(15),fill='#243f52')
 for j,(ix,mode) in enumerate(cols):
  p=Image.open(E/f'{k}-{ix}-{mode}.png').convert('RGB').resize((S,S));im.paste(p,(120+j*S,y))
im.save(D/'private-actual-comparison.jpg',quality=92,subsampling=0)
