"""Actual posed native binary raster. Same locked camera/time roster for both.
Simple opaque diffuse + embedded albedo, not stock PBR/browser. No model edits."""
import argparse,ctypes,io,json,time,math
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from verify_native import GLB,save,sha
def draw_frame(g,clip,t,yaw,scope,clay,lib,size=450):
 target=np.array([0,1.56 if scope=='head' else .85,0]);h=.34 if scope=='head' else 1.92;ang=np.deg2rad(yaw);cs,sn=np.cos(ang),np.sin(ang)
 depth=np.full((size,size),-np.inf,dtype=np.float64);rgb=np.full((size,size,3),[225,229,236],dtype=np.uint8);w,m=g.matrices(clip,t)
 light=np.array([.46,.6,.66]);light/=np.linalg.norm(light)
 for name,i in g.meshes.items():
  if scope=='head' and name in ('Hair','Temporal_roots'):continue
  P,N=g.posed(i,w,m);P=P-target
  S=np.ascontiguousarray(np.c_[size*(.5+(P[:,0]*cs-P[:,2]*sn)/h),size*(.5-P[:,1]/h),P[:,0]*sn+P[:,2]*cs],dtype=np.float64)
  if N is None:raise ValueError('missing authored normals')
  off=0
  for pr in g.prm(i):
   a=pr['attributes'];n=len(g.arr(a['POSITION']));ss=np.ascontiguousarray(S[off:off+n]);nn=np.ascontiguousarray(N[off:off+n])
   I=np.ascontiguousarray(g.arr(pr['indices']).reshape(-1,3),dtype=np.int32)
   C=np.ascontiguousarray(g.arr(a['COLOR_0'])[:,:3] if 'COLOR_0'in a else np.ones((n,3)),dtype=np.float64)
   material=g.j['materials'][pr['material']];pbr=material.get('pbrMetallicRoughness',{});f=np.ascontiguousarray(pbr.get('baseColorFactor',[1,1,1,1])[:3],dtype=np.float64)
   if material.get('alphaMode','OPAQUE')!='OPAQUE':raise ValueError('diagnostic expects opaque materials')
   tex=np.zeros((1,1,3),dtype=np.uint8);tw=th=0;wraps=wrapt=10497;uv=np.zeros((n,2),dtype=np.float64)
   if 'baseColorTexture'in pbr:
    tx=pbr['baseColorTexture'];tt=g.j['textures'][tx['index']];im=g.j['images'][tt['source']]
    tex=np.ascontiguousarray(Image.open(io.BytesIO(g.buf(im['bufferView']))).convert('RGB'),dtype=np.uint8);th,tw,_=tex.shape
    sm=g.j['samplers'][tt['sampler']] if 'sampler'in tt else {};wraps=sm.get('wrapS',10497);wrapt=sm.get('wrapT',10497)
    uv=np.ascontiguousarray(g.arr(a['TEXCOORD_'+str(tx.get('texCoord',0))]),dtype=np.float64)
   lib.draw(size,size,ptr(ss),ptr(nn),ptr(C),ptr(uv),ptr(I),len(I),ptr(tex),tw,th,wraps,wrapt,ptr(f),int(material.get('doubleSided',False)),int('KHR_materials_unlit'in material.get('extensions',{})),int(clay),ptr(light),ptr(depth),ptr(rgb));off+=n
 return rgb,int(np.isfinite(depth).sum())
def ptr(a):return ctypes.c_void_p(a.ctypes.data)
def main():
 p=argparse.ArgumentParser();p.add_argument('--native',type=Path,required=True);p.add_argument('--exported',type=Path,required=True);p.add_argument('--renderer',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();g=[GLB(a.native),GLB(a.exported)];lib=ctypes.CDLL(str(a.renderer.resolve()));lib.draw.restype=None
 rows=[('Neutral, front',None,0,0,'head'),('Neutral, +40°',None,0,40,'head'),('Blink + jaw, 0.45s, front','Q9e5_BlinkJaw',.45,0,'head'),('Blink + jaw, 0.45s, +40°','Q9e5_BlinkJaw',.45,40,'head'),('Idle_Look, 1.90s, front','Idle_Look',1.9,0,'head'),('Idle_Look, 1.90s, +40°','Idle_Look',1.9,40,'head'),('Walk_Loop, .465s, +40°','Walk_Loop',.465,40,'full'),('Jump_Land, .633s, +40°','Jump_Land',.6333335041999817,40,'full')]
 size=450;f='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf';font=ImageFont.truetype(f,18);head=ImageFont.truetype(f,23);small=ImageFont.truetype(f,15);out={'source_sha256':[sha(a.native),sha(a.exported)],'renderer':'original CPU indexed triangles, interpolated authored normals, fixed diffuse lighting and embedded albedo (no PBR); hair hidden head-only','resolution_each':[size,size],'rows':[]}
 for clay in [False,True]:
  board=Image.new('RGB',(2*size+36,(size+32)*len(rows)+60),'#f5f7fa');d=ImageDraw.Draw(board)
  d.text((12,8),'Native glTF A',fill='#202736',font=head);d.text((size+24,8),'Blender export B',fill='#202736',font=head);d.text((12,35),'Actual CPU posed indexed '+('clay' if clay else 'diffuse / original albedo'),fill='#455367',font=small)
  for ri,(name,clip,t,yaw,scope) in enumerate(rows):
   y=60+(size+32)*ri;d.text((12,y+5),name+('  |  hair hidden' if scope=='head'else ''),fill='#202736',font=font)
   for k,model in enumerate(g):
    q=time.perf_counter();im,count=draw_frame(model,clip,t,yaw,scope,clay,lib,size)
    board.paste(Image.fromarray(im),(12+k*(size+12),y+27));out['rows'].append({'arm':'AB'[k],'label':name,'clip':clip,'seconds':t,'yaw_pitch':[yaw,0],'scope':scope,'clay':clay,'visible_pixels':count,'render_seconds':time.perf_counter()-q,'pixel_sha256':__import__('hashlib').sha256(im.tobytes()).hexdigest()})
   print(clay,name,flush=True)
  board.save(a.out/('actual-roundtrip-clay.jpg' if clay else 'actual-roundtrip-color.jpg'),quality=91,subsampling=0)
 save(a.out/'actual-cpu-render-receipt.json',out)
if __name__=='__main__':main()
