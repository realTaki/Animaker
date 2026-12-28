from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
import sys
O=Path(sys.argv[1]);full=Image.open(O/'full-before-after.jpg');bust=Image.open(O/'bust-before-after.jpg')
w=900;h=1690;out=Image.new('RGB',(w,h),'#f8f8f8');d=ImageDraw.Draw(out)
f=ImageFont.load_default(size=22);fs=ImageFont.load_default(size=14)
d.text((10,5),'Manju | 43,002 to 25,088 triangles (-41.7%)',font=f,fill='#25293a')
d.text((10,33),'Same-camera genuine GLB; visual near-equivalence, physical gate not passed',font=fs,fill='#8f3131')
for col,i in enumerate([0,1,3]):
 for row,k in enumerate([0,1,2]):
  c=full.crop((i*320,k*565,(i+1)*320,k*565+540)).resize((222,375))
  out.paste(c,(col*300+39,55+row*395))
  d.text((col*300+14,431+row*395),f'{["Reference film","Original 43,002 T","Reduced 25,088 T"][row]} | {[0,45,180][col]} deg',font=fs,fill='#333')
for col,i in enumerate([0,1,3]):
 for row,k in enumerate([0,1]):
  c=bust.crop((i*350,k*465,(i+1)*350,k*465+440)).crop((10,0,340,315));c=c.resize((225,215));out.paste(c,(col*300+37,1242+row*225))
  d.text((col*300+10,1243+row*225),f'{["Original","Reduced"][row]} head',font=fs,fill='#333')
out.save(O/'comparison-compact.jpg',quality=92)
