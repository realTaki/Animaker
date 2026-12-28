"""Compare existing genuine canonical AI reference sheets without changing pixels/geometry."""
import argparse,hashlib,json,pathlib,textwrap
from PIL import Image,ImageDraw,ImageFont
D=pathlib.Path(__file__).resolve().parent
def main():
 p=argparse.ArgumentParser();p.add_argument('--inputs',type=pathlib.Path,required=True);p.add_argument('--out',type=pathlib.Path,required=True);a=p.parse_args()
 data=json.loads((D/'willow-observations.json').read_text());W,H=270,430;out=Image.new('RGB',(W*4,60+len(data['sheets'])*H),(248,249,250));dr=ImageDraw.Draw(out);font_dir=pathlib.Path('/usr/share/fonts/opentype/urw-base35');b=ImageFont.truetype(str(font_dir/'NimbusSans-Bold.otf'),15);f=ImageFont.truetype(str(font_dir/'NimbusSans-Regular.otf'),12)
 dr.text((7,5),'Willow genuine AI reference challenge: wearer-side vs ordinary visibility',font=b,fill='#18212c')
 dr.text((7,28),'Historical drawings, nominal poses only. Orange = candidate conflict / uncertain; green = consistent or plausible occlusion.',font=f,fill='#18212c')
 for i,s in enumerate(data['sheets']):
  path=a.inputs/s['file'];assert hashlib.sha256(path.read_bytes()).hexdigest()==s['sha256']
  im=Image.open(path).convert('RGB');assert list(im.size)==s['image_size'];edges=s['presentation_crop_x_edges']
  for j,v in enumerate(s['panels']):
   x=j*W;y=60+i*H;crop=im.crop((edges[j],0,edges[j+1],im.height));crop.thumbnail((W-8,315))
   dr.text((x+5,y+3),s['label'],font=b,fill='#18212c');dr.text((x+5,y+20),v['pose'],font=f,fill='#18212c')
   out.paste(crop,(x+(W-crop.width)//2,y+38))
   amb='ambiguous'in v['classification']or'candidate'in v['classification'];color='#a84e0c'if amb else '#1e6e50'
   lines=textwrap.wrap(v['finding'],width=37)
   for k,line in enumerate(lines[:7]):dr.text((x+6,y+356+k*13),line,font=f,fill=color)
 out.save(a.out,quality=91)
if __name__=='__main__':main()
