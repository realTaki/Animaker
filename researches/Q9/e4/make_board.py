"""Actual source/render comparison figures from frozen trial, no rerender."""
from pathlib import Path
import json,argparse,numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import binary_erosion
P=Path(__file__).resolve().parent
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--source',type=Path,required=True);a=ap.parse_args();o=a.out;r=json.loads((o/'result.json').read_text());f=json.loads((o/'followup.json').read_text());stock=Image.open(o/'stock.png').convert('RGB')
 colW=190;rowH=241;left=258;W=left+8*colW+24;bg='#172133';fg='#e8ebf1';muted='#a6b3c7';green='#79e0c2';gold='#ffc381'
 try:
  font=lambda z,b=False:ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-'+('Bold'if b else'Regular')+'.ttf',z)
  font(20)
 except:font=lambda z,b=False:ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans'+('-Bold'if b else'')+'.ttf',z)
 def tiles(im,d,x,y,p,w=colW-8,h=rowH-14):
  p=p.convert('RGB').copy();p.thumbnail((w,h),Image.Resampling.LANCZOS);d.rectangle((x,y,x+w,y+h),fill='#263041');im.paste(p,(x+(w-p.width)//2,y+(h-p.height)//2))
 labels=['Original concept source','Stock GLTFLoader color','Three-Live CPU color','Stock clay material','Three-Live clay material','Fixed mask difference']
 im=Image.new('RGB',(W,150+6*rowH+110),bg);d=ImageDraw.Draw(im);t=lambda x,y,s,n=19,c=fg,b=False:d.text((x,y),s,font=font(n,b),fill=c)
 t(22,15,'Q9/e4  |  NATIVE CPU CAMERA VERIFICATION ON ACTUAL WILLOW',31,fg,True)
 t(22,54,'Same true 15-mesh GLB, identical authored perspective cameras. Original source angles are estimates; two pitched views are additional.',19,muted)
 t(22,76,'All 8 fixed silhouettes pass (IoU ≥0.99765; boundary P95 1 px). Color and clay appearance fail. Geometry not re-fitted.',19,gold,True)
 for i,x in enumerate(r['rows']):
  c=x['camera'];xx=left+i*colW;t(xx,113,f"{c['yaw']:+.1f}° / {c['pitch']:+.0f}°",20,green,True)
 for k,label in enumerate(labels):
  y=150+k*rowH;d.line((18,y-3,W-18,y-3),fill='#44546a',width=1);t(22,y+5,label,17,fg,True)
  if k==0:t(22,y+33,'Existing six reference crops',16,muted)
  if k==5:
   t(22,y+33,'white: shared',16,muted);t(22,y+55,'cyan: stock-only',16,'#38eacb');t(22,y+77,'orange: native-only',16,'#ff9b53')
  for i,q in enumerate(r['rows']):
   x=left+i*colW;cam=q['camera']
   if k==0:
    if cam['frame'] is None:
     d.rectangle((x,y,x+colW-8,y+rowH-14),fill='#263041');t(x+12,y+85,'No source image',17,muted);continue
    p=Image.open(a.source/f"source-bare-{cam['frame']}.jpg")
   elif k==1:p=stock.crop((i*280,0,(i+1)*280,350))
   elif k==2:p=Image.open(o/f'{i:02d}-color.png')
   elif k==3:p=stock.crop((i*280,350,(i+1)*280,700))
   elif k==4:p=Image.open(o/f'{i:02d}-clay.png')
   else:
    A=np.array(Image.open(o/f'{i:02d}-stock-mask.png'))>0;B=np.array(Image.open(o/f'{i:02d}-native-mask.png'))>0
    z=np.zeros((*A.shape,3),np.uint8)+np.array([30,39,54],np.uint8);z[A&B]=[210,220,226];z[A&~B]=[38,234,203];z[B&~A]=[255,155,83];p=Image.fromarray(z)
   tiles(im,d,x,y,p)
   if k==5:t(x,y+rowH-15,f"IoU {q['fixedIoU']:.5f}",14,green)
 y=150+6*rowH
 t(22,y+8,'Cold official Boa mask loop: 12.42s for 8 views. Persistent local MCP Node engine: 0.646s, all eight PNGs byte-exact to Boa.',20,green,True)
 t(22,y+37,'Native first-pass RGB MAE 44.25–51.68/255; clay 9.28–49.95/255. CPU clay also retains imported vertex colors.',18,muted)
 t(22,y+64,'Original body/face art remains WIP. Source rows and actual color comparisons are real; masks compare projection, not true 3D likeness.',18,muted)
 im.save(o/'analysis-primary.jpg',quality=89,optimize=True)
 # Four-view view-only inverse tone mapping, actual images.
 im=Image.new('RGB',(1340,1020),bg);d=ImageDraw.Draw(im);t=lambda x,y,s,n=20,c=fg,b=False:d.text((x,y),s,font=font(n,b),fill=c)
 t(20,15,'Q9/e4 follow-up  |  DETERMINISTIC VIEW-ONLY TEXTURE ADAPTATION',28,fg,True);t(20,49,'Inverse published CPU tone map + gamma; only skin/iris textures changed in a disposable diagnostic copy. No geometry edit or RGB fit.',17,muted)
 labels=['Stock actual unlit','Native original direct','Native adapted texture']
 for k,label in enumerate(labels):
  y=100+k*284;t(16,y+8,label,17,fg,True)
  for j,q in enumerate(f['emissiveRows']):
   i=q['index'];x=204+j*280
   if k==0:p=stock.crop((i*280,0,(i+1)*280,350))
   elif k==1:p=Image.open(o/f'{i:02d}-color.png')
   else:p=Image.open(o/f'{i:02d}-emissive.png')
   tiles(im,d,x,y+16,p,267,248)
   if k==0:t(x,y-6,f"camera {i:02d}",16,green)
   if k==1:t(x,y+266,f"whole MAE {q['oldNative']['wholeInteriorMae']:.2f}/255",16,gold)
   if k==2:t(x,y+266,f"whole MAE {q['emissiveNative']['wholeInteriorMae']:.2f}/255",16,green)
 t(16,972,'Four-camera mechanism check only. Ear vertex pigment and other material semantics remain untested for full parity.',18,muted)
 im.save(o/'analysis-emissive.jpg',quality=90,optimize=True)
if __name__=='__main__':main()
