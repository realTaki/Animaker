"""Second render-only fallback (VTK lacked X): identical frozen actual GLB arrays,
weights/cameras/light/ortho/target, deterministic NumPy orthographic depth raster.
The same visible triangle pixel yields a geometry-derived smooth clay and actual
linear vertex tint diagnostic. No texture, stock GLTFLoader, rig, or full head
material evaluations. Coordinates remain original model bind-space.
"""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from PIL import Image
from evaluate import EXPECTED,read_glb,arrhash
from capture import CAMERAS,WEIGHTS

H=W=400; TARGET=np.array([0,1.480,.071]); SCALE=.085
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-20)
def mesh_data(mesh,w):
 P=mesh['P'].astype(float)+w*mesh['D'].astype(float);F=mesh['I'].astype(int)
 T=P[F];G=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0])
 N=np.zeros_like(P)
 for i in range(3):np.add.at(N,F[:,i],G)
 N=unit(N)
 c=mesh['attrs'].get('COLOR_0')
 if c is None:C=np.repeat([[.75,.6,.5]],len(P),axis=0)
 else:
  C=c[:,:3].astype(float)
  if np.issubdtype(c.dtype,np.integer):C/=np.iinfo(c.dtype).max
 return P,F,N,np.clip(C,0,1)
def srgb(x):
 x=np.clip(x,0.,1.)
 return np.where(x<=.0031308,12.92*x,1.055*x**(1/2.4)-.055)
def render(meshes,yaw,pitch,light):
 ya,pi=np.deg2rad([yaw,pitch]);eye=unit(np.array([np.sin(ya)*np.cos(pi),np.sin(pi),np.cos(ya)*np.cos(pi)]))
 right=unit(np.cross([0,1,0],eye));up=np.cross(eye,right)
 zbuf=np.full((H,W),-np.inf,float);nout=np.zeros((H,W,3));cout=np.zeros((H,W,3));L=unit(np.array(light,dtype=float))
 for P,F,N,C in meshes:
  M=(P-TARGET)
  XY=np.c_[(M@right)/(2*SCALE)*W+W/2, -(M@up)/(2*SCALE)*H+H/2];Z=M@eye
  st=XY[F];zb=Z[F]
  lo=np.floor(st.min(1)).astype(int);hi=np.ceil(st.max(1)).astype(int)
  valid=np.flatnonzero((lo[:,0]<W)&(hi[:,0]>=0)&(lo[:,1]<H)&(hi[:,1]>=0))
  for i in valid:
   x0,y0=np.maximum(lo[i],0);x1,y1=np.minimum(hi[i],[W-1,H-1]);v0,v1,v2=st[i]
   t1=v1-v0;t2=v2-v0;det=t1[0]*t2[1]-t1[1]*t2[0]
   if abs(det)<1e-12:continue
   xx,yy=np.meshgrid(np.arange(x0,x1+1)+.5,np.arange(y0,y1+1)+.5)
   dx=xx-v0[0];dy=yy-v0[1];u=(dx*t2[1]-dy*t2[0])/det;v=(t1[0]*dy-t1[1]*dx)/det
   z=zb[i,0]+u*(zb[i,1]-zb[i,0])+v*(zb[i,2]-zb[i,0])
   zroi=zbuf[y0:y1+1,x0:x1+1]
   ok=(u>=-1e-10)&(v>=-1e-10)&(u+v<=1+1e-10)&(z>zroi)
   if not np.any(ok):continue
   zroi[ok]=z[ok];b=np.c_[1-u[ok]-v[ok],u[ok],v[ok]]
   nout[y0:y1+1,x0:x1+1][ok]=b@N[F[i]]
   cout[y0:y1+1,x0:x1+1][ok]=b@C[F[i]]
 mask=np.isfinite(zbuf);n=unit(nout[mask])
 # Two-facing visible surface normals to avoid unlit back-face diagnostic.
 n=np.where((n@eye)[:,None]<0,-n,n)
 illum=.36+.64*np.maximum(0,n@L)
 images={}
 for style in ('clay','tint'):
  a=np.tile(np.array([237,240,244],dtype=np.uint8),(H,W,1))
  base=np.repeat([[.63,.60,.56]],len(n),axis=0) if style=='clay' else cout[mask]
  a[mask]=np.rint(srgb(base*illum[:,None])*255).astype(np.uint8)
  images[style]=Image.fromarray(a)
 return images,int(mask.sum())
def main():
 ap=argparse.ArgumentParser()
 for k in ('r192','r193','r194','out'):ap.add_argument('--'+k,required=True,type=Path)
 a=ap.parse_args();a.out.mkdir(exist_ok=False,parents=True)
 data={arm:read_glb(getattr(a,arm.lower()),arm) for arm in EXPECTED};m=data['R194'][0]
 data['R194_oldD']=({**m,'D':data['R193'][0]['D']},None)
 receipt={'method':'NumPy actual indexed triangle depth raster, geometry-derived smooth normal Lambert diagnostic, optionally actual vertex tint only; no texture, standard-loader, rig or full scene. No synthetic assets or fitting.','shapeSources':EXPECTED,'views':[]}
 for arm,(mesh,pen) in data.items():
  for wi,w in enumerate(WEIGHTS):
   meshes=[mesh_data(mesh,w)]+([mesh_data(pen,w)] if pen else [])
   for vi,(yaw,pitch,L) in enumerate(CAMERAS):
    im,mask=render(meshes,yaw,pitch,L)
    for style,im0 in im.items():
     p=a.out/f'{arm}-v{vi}-w{wi}-{style}.png';im0.save(p)
     receipt['views'].append({'arm':arm,'w':w,'view':vi,'yaw':yaw,'pitch':pitch,'light':L,'style':style,'target':TARGET.tolist(),'scale':SCALE,'visible_pixels':mask,'P_sha':arrhash(mesh['P']),'I_sha':arrhash(mesh['I']),'D_sha':arrhash(mesh['D']),'png':p.name,'sha':hashlib.sha256(p.read_bytes()).hexdigest()})
  print(arm,flush=True)
 (a.out/'receipt.json').write_text(json.dumps(receipt,indent=2))
if __name__=='__main__':main()
