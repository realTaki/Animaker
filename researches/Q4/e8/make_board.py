"""Display actual captured source and candidate RGB, never generate a substitute."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import sys,json,hashlib
p=Path(sys.argv[1] if len(sys.argv)>1 else '.');ev=p/'evaluation';r=json.loads((ev/'result.json').read_text());obs=json.loads((p/'held/observations/receipt.json').read_text());rows={a['id']:a for a in r['rows']};O={a['id']:a for a in obs['rows']}
# Chosen communication views: two unilateral held events, bilateral,
# two neutral oblique states, and one frontal diagnostic endpoint.
cases=['v003','v024','v052','v059','v066','v070']; W=1230;H=220+310*len(cases);im=Image.new('RGB',(W,H),'#f7f6f2');d=ImageDraw.Draw(im)
font='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf';bold='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
F=lambda size,b=False:ImageFont.truetype(bold if b else font,size)
def txt(x,y,t,size=18,b=False,fill='#23252b'):d.text((x,y),t,font=F(size,b),fill=fill)
cols=[174,437,700,963];names=['Actual staged source','A: GNM raw','B: neutral offset','C: RGB aperture']
txt(25,14,'Pilot R212: does observed eyelid motion drive the real rig?',30,True)
txt(26,57,'Known source camera + authored blink controls; not an external video or a whole-face tracker.',17)
for i,name in enumerate(names):txt(cols[i],91,name,19,True)
for i,a in enumerate(['A','B','C'],1):
 m=r['metrics'][a];mae='N/A'if m['mae_conditional']is None else f"{m['mae_conditional']:.3f}";txt(cols[i],122,f"Coverage {m['coverage']:.1%} | MAE {mae}",17)
 txt(cols[i],145,f"New contact occurrences {m['new_strict_occurrences_vs_source_state']}",16,False,'#a52f2f'if m['new_strict_occurrences_vs_source_state']else '#263c35')
 txt(cols[i],168,f"{r['verdict'][a].upper()} ({sum(r['gates'][a].values())}/{len(r['gates'][a])} gates)",16,True,'#a52f2f')
txt(25,194,'U = unknown; mesh holds last accepted value (starts at zero). L/R = native sides. New pairs are relative to same staged source.',15)
for j,key in enumerate(cases):
 q=rows[key];y=220+j*310
 txt(14,y+7,f'{key} | {q["yaw"]:+g}°',17,True);txt(14,y+34,q['event']+' event',16);txt(14,y+57,f"true L {q['true']['L']:.2f}",16);txt(14,y+79,f"true R {q['true']['R']:.2f}",16)
 for i,(a,x) in enumerate(zip(['T','A','B','C'],cols)):
  if a=='T':path=p/'held/observations'/O[key]['image'];h=O[key]['image_sha256']
  else:path=ev/'actual-rendered'/q['actual_aperture'][a]['image'];h=q['actual_aperture'][a]['image_sha256']
  assert hashlib.sha256(path.read_bytes()).hexdigest()==h
  z=Image.open(path).convert('RGB');z=z.resize((250,250),Image.Resampling.LANCZOS);im.paste(z,(x,y+4))
  v=q['true']if a=='T'else q['controls'][a];f=lambda n:'U'if n is None else f'{n:.3f}';txt(x,y+258,f"L {f(v['L'])}   R {f(v['R'])}",18,True)
  if a!='T':txt(x,y+282,f"New strict pairs: {q['physical'][a]['new_exact_pairs_vs_source_state']}",14)
 d.line((14,y+304,W-14,y+304),fill='#b8b8b0',width=1)
file=ev/'comparison-board.jpg';im.save(file,quality=90,optimize=True);print(file,hashlib.sha256(file.read_bytes()).hexdigest(),im.size)
