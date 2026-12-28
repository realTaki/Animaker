"""Actual evaluated Blender world triangles -> fixed orthographic clay diagnostic.
The original C++ raster is the shared Q9/e5 implementation."""
import argparse,ctypes,hashlib,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
def ptr(a):return ctypes.c_void_p(a.ctypes.data)
def render(p,angle,lib,size=280):
 z=np.load(p);target=np.array([0,1.56,0.]);h=.34;a=np.deg2rad(angle);cs,sn=np.cos(a),np.sin(a)
 rgb=np.full((size,size,3),[225,229,236],np.uint8);depth=np.full((size,size),-np.inf,np.float64);light=np.array([.46,.60,.66]);light/=np.linalg.norm(light)
 for k,name in enumerate(z['names']):
  P=z[f'P{k}']-target;N=np.ascontiguousarray(z[f'N{k}'],np.float64);I=np.ascontiguousarray(z[f'I{k}'],np.int32)
  S=np.ascontiguousarray(np.c_[size*(.5+(P[:,0]*cs-P[:,2]*sn)/h),size*(.5-P[:,1]/h),P[:,0]*sn+P[:,2]*cs],np.float64)
  c=np.ones((len(P),3),np.float64);uv=np.zeros((len(P),2),np.float64);f=np.ones(3,np.float64);tex=np.zeros((1,1,3),np.uint8)
  lib.draw(size,size,ptr(S),ptr(N),ptr(c),ptr(uv),ptr(I),len(I),ptr(tex),0,0,10497,10497,ptr(f),1,0,1,ptr(light),ptr(depth),ptr(rgb))
 return rgb,int(np.isfinite(depth).sum())
def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--raster',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();D=a.root;lib=ctypes.CDLL(str(a.raster.resolve()));lib.draw.restype=None
 cols=[('Baseline',D/'baseline-capture'),('Repeated CLI',D/'evaluation/A1-capture'),('One batch CLI',D/'evaluation/B1-capture'),('Official MCP',D/'evaluation/C1-capture')];sz=280;gap=12;top=83;stride=sz+34;W=4*sz+5*gap
 im=Image.new('RGB',(W,top+4*stride+35),'#f6f8fb');d=ImageDraw.Draw(im);font='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf';bold='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf';h=ImageFont.truetype(bold,23);f=ImageFont.truetype(font,16)
 d.text((12,10),'Q9/e8 • Same six actual native edits across three tool workflows',font=h,fill='#18212e')
 d.text((12,41),'Blender 5.2.6 • actual evaluated indexed geometry • fixed cameras • clay (hair hidden)',font=f,fill='#495772')
 for c,(label,_x)in enumerate(cols):d.text((12+c*(sz+gap),67),label,font=f,fill='#18212e')
 receipts=[]
 for i,(state,angle,label)in enumerate([('neutral',0,'Neutral front'),('neutral',40,'Neutral +40°'),('blinkjaw',0,'Actual blink + jaw front'),('blinkjaw',40,'Actual blink + jaw +40°')]):
  y=top+i*stride;d.text((12,y+3),label,font=f,fill='#495772');pixels=[]
  for c,(title,loc)in enumerate(cols):
   data,count=render(loc/f'{state}-actual-evaluated-head.npz',angle,lib,sz);pixels.append(data);im.paste(Image.fromarray(data),(gap+c*(sz+gap),y+25));receipts.append({'row':label,'column':title,'visible_pixels':count,'rgb_sha256':hashlib.sha256(data.tobytes()).hexdigest()})
  assert np.array_equal(pixels[1],pixels[2]) and np.array_equal(pixels[1],pixels[3]),'actual distinct output pixels'
 d.text((12,top+4*stride+12),'All three tool outputs are pixel-identical on these four actual clay views. Same intended geometry edits; not an art candidate.',font=f,fill='#18212e')
 im.save(a.out/'actual-workflow-clay.jpg',quality=92,subsampling=0)
 (a.out/'render-receipt.json').write_text(json.dumps({'scope':'actual Blender evaluated world triangle renderer, clay, fixed source coordinates','all_three_outputs_pixel_identical_all_four_views':True,'rows':receipts},indent=2)+'\n')
if __name__=='__main__':main()
