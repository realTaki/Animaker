"""Public numeric chart only; no source images, geometry or render pixels."""
import json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parent
r=json.load(open(D/'result.json' if (D/'result.json').exists()else D/'evaluation/result.json'))
A,B=[r['arms'][k]for k in 'AB'];im=Image.new('RGB',(900,565),'#f4f5f6');d=ImageDraw.Draw(im);f=lambda n:ImageFont.load_default(size=n)
d.text((24,18),'Actual native spiral: two modeling families',font=f(26),fill='#263447');d.text((24,52),'Scalar evidence only | same 4 observed masks, 960 triangles and 13 proposals each',font=f(15),fill='#465968')
rows=[('Held mean silhouette IoU',A['gates']['mean_IoU']*100,B['gates']['mean_IoU']*100,100,'%',85,'higher'),('Held intrahull negative space',A['gates']['mean_gap_preservation']*100,B['gates']['mean_gap_preservation']*100,100,'%',95,'higher'),('True sampled surface RMS',A['surface']['source_to_candidate_RMS_mm'],B['surface']['source_to_candidate_RMS_mm'],15,' mm',8,'lower'),('True mean phase error',A['phase']['mean_wrapped_phase_deg'],B['phase']['mean_wrapped_phase_deg'],35,'°',25,'lower')]
for i,(label,a,b,cap,suf,thr,dr)in enumerate(rows):
 y=92+i*102;d.text((24,y),label,font=f(17),fill='#203240');d.text((690,y),f"Gate {('≥' if dr=='higher' else '≤')}{thr}{suf}",font=f(14),fill='#465968')
 for j,(k,v,col)in enumerate([('A direct',a,'#277daf'),('B spiral',b,'#db835b')]):
  yy=y+26+j*27;d.text((24,yy+1),k,font=f(14),fill='#203240');d.rounded_rectangle((138,yy,670,yy+18),radius=5,fill='#e4e8ec');d.rounded_rectangle((138,yy,138+int(532*v/cap),yy+18),radius=5,fill=col);d.text((680,yy-1),f'{v:.2f}{suf}',font=f(16),fill='#203240')
  x=138+int(532*thr/cap);d.line((x,yy-2,x,yy+20),fill='#263447',width=2)
d.text((24,514),'A 7/8, B 3/8 absolute source-relative gates; both rejected. A/B self0, context639/629 (source710).',font=f(15),fill='#8a3635')
d.text((24,538),'Source and all geometry/capture images stay private. One selected actual asset, no braid or motion claim.',font=f(13),fill='#465968');im.save(D/'scalar-comparison.png')
