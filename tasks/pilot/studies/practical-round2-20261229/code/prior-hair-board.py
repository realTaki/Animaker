from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).parent
w,h=300,340
s=Image.open(D/'views/actual-bust-comparison.jpg')
paths=['prior-dense-bust-stock','bust-final-stock','prior-assisted-bust-stock']
ims=[Image.open(D/('views/'+x+'.png'))for x in paths]
out=Image.new('RGB',(1800,5*h+110),'#eef0f4');d=ImageDraw.Draw(out);f=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',24)
d.text((12,8),'Pilot · exact old native hair as a prior: 55,456T -> 6,170T in 30 paired chart pieces',font=f,fill='#233b50')
d.text((12,42),'Original generated reference | dense native | independent round 2 motion geometry | prior-assisted same body/head | prior-assisted clay',font=f,fill='#233b50')
for i in range(6):
 x=i*w
 out.paste(s.crop((x,94,x+w,94+h)),(x,90))
 for j,im in enumerate(ims):out.paste(im.crop((x,0,x+w,h)),(x,90+(j+1)*h))
 out.paste(ims[-1].crop((x,h,x+w,2*h)),(x,90+4*h))
 for j,l in enumerate(['Actual source','Old dense','Round2 motion','Prior-assisted','Prior-assisted clay']):
  yy=90+j*h;d.rectangle((x,yy,x+w,yy+20),fill='#eef0f4');d.text((x+5,yy+1),l,fill='#233b50')
out.save(D/'views/actual-prior-assisted-comparison.jpg',quality=92)
out.resize((1350,round(out.height*.75)),Image.Resampling.LANCZOS).save(D/'views/actual-prior-assisted-review.jpg',quality=92)
