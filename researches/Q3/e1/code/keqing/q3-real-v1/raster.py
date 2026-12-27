from pathlib import Path
import numpy as np
from PIL import Image
SIZE=384; SC=640.; H=.5; CENTER=np.array([.135,1.095,-.16])
TRAIN=[(0,0),(30,0),(60,0),(90,0),(120,0),(150,0)]
HELD=[(15,0),(75,0),(105,0),(165,0),(-38,20),(66,-25),(118,15),(-145,-20)]
def camera(yaw,pitch):
 a,b=np.deg2rad([yaw,pitch]);r=np.array([np.cos(a),0,-np.sin(a)]);f=np.array([np.sin(a)*np.cos(b),np.sin(b),np.cos(a)*np.cos(b)]);u=np.cross(f,r);return np.stack([r,u,f])
def private_local(path):
 a=np.load(path);p=a['V'];return np.c_[p[:,0],p[:,2],-p[:,1]]-CENTER,a['F']
def render(P,F,yaw,pitch):
 m=camera(yaw,pitch);q=P@m.T;uv=q[:,:2]*[SC,-SC]+SIZE/2
 depth=np.full((SIZE,SIZE),-np.inf);rgb=np.full((SIZE,SIZE,3),[242,240,238],np.uint8)
 light=np.array([-.4,.6,.8]);light/=np.linalg.norm(light)
 for face in F:
  p=uv[face];lo=np.maximum(np.floor(p.min(0)).astype(int),0);hi=np.minimum(np.ceil(p.max(0)).astype(int),SIZE-1)
  if np.any(lo>hi):continue
  x0,y0=lo;x1,y1=hi;X,Y=np.meshgrid(np.arange(x0,x1+1)+.5,np.arange(y0,y1+1)+.5)
  u,v=p[1]-p[0],p[2]-p[0];det=u[0]*v[1]-u[1]*v[0]
  if abs(det)<1e-12:continue
  dx,dy=X-p[0,0],Y-p[0,1];b=(dx*v[1]-dy*v[0])/det;c=(u[0]*dy-u[1]*dx)/det;a=1-b-c
  z=a*q[face[0],2]+b*q[face[1],2]+c*q[face[2],2]
  zz=depth[y0:y1+1,x0:x1+1];mask=(a>=-1e-9)&(b>=-1e-9)&(c>=-1e-9)&(z>zz);zz[mask]=z[mask]
  t=P[face];n=np.cross(t[1]-t[0],t[2]-t[0]);length=np.linalg.norm(n);n=n/length if length else np.array([0,1,0])
  col=np.clip(np.array([162,143,203])*(.58+.42*abs(n@light)),0,255).astype(np.uint8);rgb[y0:y1+1,x0:x1+1][mask]=col
 return np.isfinite(depth),depth,rgb
def row_envelope(mask):
 out=np.zeros_like(mask,bool)
 for i,row in enumerate(mask):
  p=np.flatnonzero(row)
  if len(p):out[i,p[0]:p[-1]+1]=True
 return out
def train(source,out):
 import json
 p,f=private_local(source);out=Path(out)
 for i,(y,b) in enumerate(TRAIN):
  mask,_,rgb=render(p,f,y,b)
  Image.fromarray(mask.astype(np.uint8)*255).save(out/f'mask-{i:02}.png')
  Image.fromarray(rgb).save(out/f'anchor-{i:02}.png')
 meta=dict(size=SIZE,scale=SC,angles=TRAIN,cameras=[camera(*a).tolist()for a in TRAIN],input='isolated actual source, known cameras, mask only to fit')
 (out/'cameras.json').write_text(json.dumps(meta,indent=1))
 # Private anchor only; no held render.
 from PIL import ImageDraw
 board=Image.new('RGB',(2*SIZE,SIZE+26),'white');d=ImageDraw.Draw(board)
 for j,i in enumerate([0,3]):
  board.paste(Image.open(out/f'anchor-{i:02}.png'),(j*SIZE,26));d.text((j*SIZE+6,6),f'Actual training view {TRAIN[i][0]} degrees',fill='black')
 board.save(out/'ai-training-anchors.png')
if __name__=='__main__':
 import sys;train(sys.argv[1],sys.argv[2])
