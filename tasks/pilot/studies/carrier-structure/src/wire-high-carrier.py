import numpy as np,json,importlib.util,sys
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
spec=importlib.util.spec_from_file_location('glb','pilot-glb.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
W,H=480,520
asset=[mod.Asset('study/baseline.glb'),mod.Asset('study/high-carrier.glb')]
imgs=[np.array(Image.open('study/baseline-actual.png').convert('RGB')),np.array(Image.open('study/high-carrier-actual.png').convert('RGB'))]
camera=json.load(open('study/baseline-actual.json'))['cameras'];cams=json.load(open('study/cameras.json'));board=Image.new('RGB',(W*6,2*H+70),'#fff');draw=ImageDraw.Draw(board);font=ImageFont.truetype('/usr/share/fonts/opentype/urw-base35/NimbusSans-Regular.otf',24)
draw.text((8,8),'Exact actual exported P/I • depth-tested projected wire on the same ordinary loader clay • top old / bottom candidate',fill='#111',font=font)
def rasterwire(p,I,K):
 clip=np.c_[p,np.ones(len(p))]@K.T; q=clip[:,:3]/clip[:,3:];q[:,:2]=q[:,:2]*[W/2,-H/2]+[W/2,H/2]
 z=np.full((H,W),np.inf,np.float32)
 # Actual 3D triangle raster, no synthetic wire geometry or browser-dependent normals.
 for f in I:
  t=q[f];lo=np.maximum(0,np.floor(t[:,:2].min(0)).astype(int));hi=np.minimum([W-1,H-1],np.ceil(t[:,:2].max(0)).astype(int))
  if np.any(lo>hi):continue
  u=t[1,:2]-t[0,:2];v=t[2,:2]-t[0,:2];D=u[0]*v[1]-u[1]*v[0]
  if abs(D)<1e-8:continue
  xs=np.arange(lo[0],hi[0]+1)+.5;ys=np.arange(lo[1],hi[1]+1)+.5;wx=xs[None,:]-t[0,0];wy=ys[:,None]-t[0,1]
  a=(wx*v[1]-wy*v[0])/D;b=(u[0]*wy-u[1]*wx)/D
  ok=(a>=-1e-7)&(b>=-1e-7)&(a+b<=1+1e-7);zz=t[0,2]+a*(t[1,2]-t[0,2])+b*(t[2,2]-t[0,2])
  z0=z[lo[1]:hi[1]+1,lo[0]:hi[0]+1];np.minimum(z0,np.where(ok,zz,np.inf),out=z0)
 E=np.unique(np.sort(np.concatenate((I[:,[0,1]],I[:,[1,2]],I[:,[2,0]]),axis=0),axis=1),axis=0)
 wire=np.zeros((H,W),bool)
 for a,b in E:
  lo,hi=q[a],q[b];n=max(2,int(np.ceil(np.linalg.norm(hi[:2]-lo[:2])*2)))
  xy=lo+np.linspace(0,1,n+1)[:,None]*(hi-lo);pixels=np.floor(xy[:,:2]).astype(int);ok=(pixels[:,0]>=0)&(pixels[:,0]<W)&(pixels[:,1]>=0)&(pixels[:,1]<H)
  x,y=pixels[ok].T;d=xy[ok,2];visible=(d<=z[y,x]+4e-5)&np.isfinite(z[y,x]);wire[y[visible],x[visible]]=True
 return wire
for j,(asset,im) in enumerate(zip(asset,imgs)):
 P,I=asset.world_mesh('Face')
 for i,c in enumerate(cams):
  v=camera[c['id']];K=np.array(v['projection']).reshape(4,4).T@np.linalg.inv(np.array(v['world']).reshape(4,4).T)
  wire=rasterwire(P,I,K); img=im[1560:2080, i*W:(i+1)*W].copy();ids=im[2600:3120,i*W:(i+1)*W]
  wire&=(ids[:,:,0]>128)&(ids[:,:,1]<80)&(ids[:,:,2]<80)
  img[wire]=(img[wire].astype(float)*.44+np.array([17,66,100])*.56).astype(np.uint8)
  board.paste(Image.fromarray(img),(i*W,70+j*H))
  if j==0:draw.text((i*W+7,40),c['id'],fill='#222',font=font)
  print(j,c['id'],int(wire.sum()),flush=True)
board.save('study/high-carrier-actual-wire.jpg',quality=92)
