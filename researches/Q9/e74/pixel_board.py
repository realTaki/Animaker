from source import *
from PIL import Image,ImageDraw,ImageFont
q=J(D/'pixel-witness.json');r=J(D/'result.json')
regular='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';bold='/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf'
def f(n,b=False):return ImageFont.truetype(bold if b else regular,n)
ink='#15303c';im=Image.new('RGB',(1120,1075),'#f5f7fa');d=ImageDraw.Draw(im)
d.text((24,20),'Actual stock RGB witness | identical original geometry, different pixel',font=f(32,True),fill=ink)
d.text((24,57),'25 changed pixels total in 11 of 20 native pairs. No confirmed geometric depth tie in this diagnostic.',font=f(20),fill=ink)
for i,role in enumerate(('Willow','PC','Mobile')):
 x=max((z for z in q['actualRows']if z['role']==role),key=lambda x:x['actualMaxChannelDiff']);c=next(z for z in r['roles'][role]['actualCases']if z['id']==x['case'])
 y=98+i*306;xx,yy=x['actualChangedPixelXY'];d.text((28,y),f'{role} / {x["case"]} | actual source pixel ({xx}, {yy}); max channel difference {x["actualMaxChannelDiff"]}',font=f(21,True),fill=ink)
 aa=np.load(D/'held-render'/f'{c["sourceFrame"]}.npz')['color'];bb=np.load(D/'held-render'/f'{c["candidateFrame"]}.npz')['color']
 for j,(z,k)in enumerate(((aa,'A original'),(bb,'B reordered'))):
  p=Image.fromarray(z[:,:,:3]);p.thumbnail((230,230),Image.Resampling.LANCZOS)
  xpos=25+j*535;im.paste(p,(xpos,y+42))
  d.rectangle((xpos+xx*230/360-4,y+42+yy*230/360-4,xpos+xx*230/360+4,y+42+yy*230/360+4),outline='#e7364b',width=2)
  d.text((xpos+243,y+29),k,font=f(17,True),fill=ink)
  crop=z[yy-7:yy+8,xx-7:xx+8,:3];assert crop.shape==(15,15,3);cp=Image.fromarray(crop).resize((225,225),Image.Resampling.NEAREST);im.paste(cp,(xpos+243,y+50))
  d.rectangle((xpos+243+7*15,y+50+7*15,xpos+243+8*15-1,y+50+8*15-1),outline='#ef3048',width=2)
  d.text((xpos+242,y+278),str(z[yy,xx].tolist()),font=f(17),fill=ink)
d.text((25,1035),'Nearest-depth proxy at 25 regular sites/pixel found no swapped same-owner near-tie witness; actual MSAA sites unknown.',font=f(17),fill=ink)
im.save(D/'actual-order-pixel-witness.jpg',quality=95,subsampling=0);print(S(D/'actual-order-pixel-witness.jpg'))
