"""Approved text-only overlay on original saved actual image. No native rendering/scoring."""
from pathlib import Path
import hashlib,json
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parent;S=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
jobs=[('actual-e95-compact-depth.jpg','9b5260755d82ae81e59db7ef3573ac4e326bd4ebada7db903e661670c8a621de',(15,52,1490,89),(20,57),'Physical patch and rim topology identical. Actual clay preserves geometry; local first-hit depth error on matched visible owner.',18),('actual-e95-all-views.jpg','1d2b0cdcbdf92ac3def5626d50469a7bc694f1dc543fb4a3eed13cebf6379815',(15,1652,1765,1690),(22,1660),'Teal = source-known native patch on first-hit wire (context gray). Actual upper/lower-leg rotations are diagnostic on original rig, not captured motion.',17)]
out={}
for f,h,box,xy,t,n in jobs:
 p=D/f;assert S(p)==h;im=Image.open(p).convert('RGB');d=ImageDraw.Draw(im);d.rectangle(box,fill=(249,249,247));d.text(xy,t,font=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',n),fill='#20343c');fn=p.with_name(p.stem+'-corrected.jpg');assert not fn.exists();im.save(fn,quality=95,subsampling=0);out[f]={'originalSHA256':h,'correctedSHA256':S(fn),'presentationTextOnly':t}
with (D/'presentation-label-receipt.json').open('x')as f:json.dump(out,f,indent=2);f.write('\n')
print(out)
