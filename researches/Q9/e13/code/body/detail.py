"""Actual source GLB local diagnostic clay/wire, fixed same poses and cameras."""
from pathlib import Path
import sys,ctypes as C,json,numpy as np
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parent;R=Path(sys.argv[1]);sys.path.insert(0,str(R/'base/qa'));from posed_glb import PosedGLB
def ptr(x):return C.c_void_p(x.ctypes.data)
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-30)
lib=C.CDLL(str(D/'raster.so'));lib.raster.argtypes=[C.c_int,*([C.c_void_p]*4),C.c_int,C.c_void_p,C.c_void_p,*([C.c_double]*4),*([C.c_void_p]*6)]
S=360;names=['PC-original-copy','PC-13000','PC-12126','Mobile-original-copy']
poses=[('Elbow_L_60',[.278,1.018,-.008],.45,45,30),('Knee_L_60',[.0559,.4144,.0151],.46,90,0),('Finger_L_curl',[.532,1.014,.004],.17,5,72)]
font=lambda n:ImageFont.load_default(size=n)
def draw(P,F,center,span,yaw,pitch):
 y,p=np.deg2rad([yaw,pitch]);z=np.array([np.sin(y)*np.cos(p),np.sin(p),np.cos(y)*np.cos(p)]);x=np.array([np.cos(y),0,-np.sin(y)]);B=np.stack([x,np.cross(z,x),z],axis=1);Q=(P-center)@B;Q[:,:2]*=S/span;Q[:,1]*=-1;Q[:,:2]+=S/2;Q=np.ascontiguousarray(Q)
 C0=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]);N=np.zeros_like(P)
 for j in range(3):np.add.at(N,F[:,j],C0)
 n=np.ascontiguousarray(unit(N)@B);fn=np.ascontiguousarray(unit(C0)@B);F=np.ascontiguousarray(F,dtype='i4');O=np.zeros(len(F),'i4');light=unit(np.array([-.4,.65,1.]));dep=np.full((S,S),-np.inf,'f8');ids=np.full((S,S),-1,'i4');face=ids.copy();ims=[np.full((S,S),245,'u1')for _ in range(3)]
 lib.raster(S,ptr(Q),ptr(n),ptr(fn),ptr(F),len(F),ptr(O),ptr(light),.38,.62,.65,.55,ptr(dep),ptr(ids),ptr(face),*[ptr(a)for a in ims]);return ims[0],ims[2]
n=255;im=Image.new('RGB',(4*n,70+6*(n+23)),'#f7f4ee');dr=ImageDraw.Draw(im);dr.text((8,4),'CC0 SiroinoSotai | actual native bend detail',font=font(25),fill='#203240');dr.text((8,34),'Same source joint clips, fixed local cameras; actual clay and visible triangles.',font=font(15),fill='#203240')
for j,nm in enumerate(['PC 16,704T','PC 13,000T','PC 12,126T','Mobile 3,500T']):dr.text((j*n+7,52),nm,font=font(15),fill='#203240')
for j,nm in enumerate(names):
 m=PosedGLB(D/(nm+'.glb'));srcids=m.array(m.doc['meshes'][0]['primitives'][0]['attributes']['_SOURCE_VERTEX_ID']).ravel().astype(int);u,first,rev=np.unique(srcids,return_index=True,return_inverse=True)
 for a,(clip,center,span,yaw,pitch)in enumerate(poses):
  p=m.parts(clip=clip,time=1)[0];P=p.points[first];F=rev[p.triangles]
  clay,wire=draw(P,F,np.array(center),span,yaw,pitch)
  for k,img in enumerate([clay,wire]):
   row=a*2+k;y=70+row*(n+23);dr.text((8,y+3),clip+(' / native clay'if k==0 else' / visible native triangles'),font=font(15),fill='#203240')
   im.paste(Image.fromarray(img).convert('RGB').resize((n,n),Image.Resampling.LANCZOS),(j*n,y+23))
im.save(D/'actual-joint-comparison.jpg',quality=90,subsampling=0)
