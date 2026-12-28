from pathlib import Path
import hashlib,json
from PIL import Image,ImageDraw,ImageFont
R=Path(__file__).resolve().parent; blind=R/'blind-review'; roster=json.loads((blind/'roster.json').read_text())['rows']; sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
# Read-only analysis board for independent review. Exact raw inputs retained separately.
W,H=2220,1450;im=Image.new('RGB',(W,H),'#f5f4ef');d=ImageDraw.Draw(im);font='/usr/share/fonts/opentype/urw-base35/NimbusSans-Regular.otf';bold='/usr/share/fonts/opentype/urw-base35/NimbusSans-Bold.otf';F=lambda n,b=False:ImageFont.truetype(bold if b else font,n)
d.text((24,10),'Opaque matched face / eye-part reference sheets',font=F(30,True),fill='#22262a');d.text((25,52),'Original visible anchor vs two anonymous outputs; hidden shape and side profile remain unobserved.',font=F(21),fill='#343a40')
for i,role in enumerate(['willow','manju']):
 rr=[x for x in roster if x['role']==role];y=92+i*674;d.text((24,y),role.upper()+'  |  original anchor',font=F(24,True),fill='#22262a');x=25
 files=[(rr[0]['original_anchor'],x,370)]+[(r['sheet'],405+890*k,875)for k,r in enumerate(rr)]
 for j,(f,x,w)in enumerate(files):
  if j:d.text((x,y),rr[j-1]['opaque_id'],font=F(25,True),fill='#202020')
  z=Image.open(blind/f).convert('RGB');z.thumbnail((w,620),Image.Resampling.LANCZOS);im.paste(z,(x+(w-z.width)//2,y+33))
 d.line((18,y+665,W-20,y+665),fill='#c1c0bb',width=2)
im.save(blind/'opaque-contact.jpg',quality=90,optimize=True)
files=[blind/x for x in ['roster.json','rubric.md','opaque-contact.jpg']]+[x for x in blind.iterdir()if x.suffix.lower()in ['.png','.jpg'] and x.name!='opaque-contact.jpg']
(blind/'manifest.sha256').write_text(''.join(f'{sha(x)}  {x.name}\n'for x in sorted(files)))
