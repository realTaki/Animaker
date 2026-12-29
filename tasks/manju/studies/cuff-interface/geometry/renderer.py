"""Standard GLB readback + Animake exact CPU visibility raster, texture/vertex
albedo adapter (no claimed WebGL or physically-based rendering). No per-view
candidate fit. Source crops use reference-only paper/height registration."""
from pathlib import Path
import sys,io,json,hashlib,math,cv2,os
from PIL import Image,ImageDraw
import numpy as np
from scipy import ndimage as ndi
R=Path(sys.argv[1]);sys.path.insert(0,str(R/'base/qa'))
from posed_glb import PosedGLB,join
from render_views import Camera,raster,clay,visible_edges,faces_us
def lin(s):
 return np.where(s<=.04045,s/12.92,((s+.055)/1.055)**2.4)
def srgb(s):
 s=np.clip(s,0,1);return np.where(s<=.0031308,12.92*s,1.055*s**(1/2.4)-.055)
def load(p,filter=None,scale=1,shift=(0,0,0),clip=None,time=0):
 m=PosedGLB(p);parts=m.parts(clip=clip,time=time); geom=[];tex=[];Ns=[]
 surfaces={name:pr for n,k,name,pr in m.surfaces()}
 for pp in parts:
  if filter and not filter(pp.name):continue
  p0=pp.points*scale+shift;pp.points=p0;geom.append(pp)
  pr=surfaces[pp.name];at=pr['attributes'];mat=m.doc.get('materials',[{}])[pr.get('material',0)];pc=mat.get('pbrMetallicRoughness',{});base=np.array(pc.get('baseColorFactor',[1,1,1,1]))[:3];col=np.ones((len(p0),3))
  if 'COLOR_0' in at:col=m.array(at['COLOR_0'])[:,:3]
  col=col*base
  uv=im=None
  if 'baseColorTexture' in pc and 'TEXCOORD_0' in at:
   tx=m.doc['textures'][pc['baseColorTexture']['index']];image=m.doc['images'][tx['source']];view=m.doc['bufferViews'][image['bufferView']];start=view.get('byteOffset',0);im=lin(np.asarray(Image.open(io.BytesIO(bytes(m.file.bin[start:start+view['byteLength']]))).convert('RGB')).astype(float)/255);uv=m.array(at['TEXCOORD_0'])
  tex.append((col,uv,im))
  pp0=p0[pp.triangles];nn=np.cross(pp0[:,1]-pp0[:,0],pp0[:,2]-pp0[:,0]);n=np.zeros_like(p0)
  for k in range(3):np.add.at(n,pp.triangles[:,k],nn)
  n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-20);Ns.append(n)
 return geom,tex,Ns
def render(data,yaw,target,span,shape):
 parts,tex,nn=data;P,I,owner=join(parts);xyz=Camera(target,span,yaw,0,shape);proj=xyz(P)
 hit,bar,depth=raster(proj,I,shape,np.array([not p.two_sided for p in parts])[owner]);fg=hit>=0
 colors=np.full((*shape,3),248,np.uint8);colors2=colors.copy();w=bar[fg];ix=hit[fg];os=owner[ix];normals=np.concatenate(nn)
 N=np.einsum('ni,nij->nj',w,normals[I[ix]])@xyz.axes.T;N/=np.maximum(np.linalg.norm(N,axis=1,keepdims=True),1e-20);N=np.where(N[:,2:]<0,-N,N)
 out=np.full((len(ix),3),.5)
 start=np.r_[0,np.cumsum([len(p.points) for p in parts])]
 for k,(col,uv,im) in enumerate(tex):
  where=os==k
  if not np.any(where):continue
  local=I[ix[where]]-start[k];a=w[where];value=np.einsum('ni,nij->nj',a,col[local])
  if im is not None:
   u=np.einsum('ni,nij->nj',a,uv[local]);x=np.clip(u[:,0],0,1)*(im.shape[1]-1);y=np.clip(u[:,1],0,1)*(im.shape[0]-1);x0=np.floor(x).astype(int);y0=np.floor(y).astype(int);x1=np.minimum(x0+1,im.shape[1]-1);y1=np.minimum(y0+1,im.shape[0]-1);wx=(x-x0)[:,None];wy=(y-y0)[:,None];value*=((1-wx)*(1-wy)*im[y0,x0]+wx*(1-wy)*im[y0,x1]+(1-wx)*wy*im[y1,x0]+wx*wy*im[y1,x1])
  out[where]=value
 # A stable mild diffuse preview, no host shading or occlusion claims.
 shade=.68+.32*np.maximum(0,N@np.array([-.35,.55,.758]))
 colors[fg]=(srgb(out)*255+.5).astype(np.uint8);colors2[fg]=(srgb(out*shade[:,None])*255+.5).astype(np.uint8)
 flat=clay(P,I,hit,xyz);wire=visible_edges(proj,I[faces_us(proj,I)|np.array([p.two_sided for p in parts])[owner]],depth,span*.0009)
 return dict(color=colors2,albedo=colors,clay=flat,wire=wire,mask=fg)
def source(cap,f,shape,Hpix,body=True):
 cap.set(1,f);ok,im=cap.read();assert ok
 rgb=im[:,:,::-1];bg=np.median(np.concatenate([rgb[:35].reshape(-1,3),rgb[:,:20].reshape(-1,3),rgb[:,-20:].reshape(-1,3)]),axis=0);m=np.abs(rgb.astype(float)-bg).max(2)>25
 # Clean source-only segmentation. Keep connected drawing, reject floor shadow low saturation.
 if not body:
  # Use the exact shared film-head crop/matte rule for untextured skin.
  # The generic dark-body threshold incorrectly lost known pale profiles.
  q=rgb[40:840,60:680].astype(int)
  paper=np.median(np.concatenate([q[:12].reshape(-1,3),q[:,:6].reshape(-1,3),q[:,-6:].reshape(-1,3)]),0)
  mm=np.pad(np.abs(q-paper).max(2)>10,1);mm[-1]=True
  mm=ndi.binary_opening(ndi.binary_fill_holes(mm)[1:-1,1:-1],iterations=2)
  l,n=ndi.label(mm);mm=l==1+int(np.argmax(ndi.sum(mm,l,range(1,n+1))))
  m=np.zeros(rgb.shape[:2],bool);m[40:840,60:680]=mm
 else:
  l,n=ndi.label(m);m=l==1+int(np.argmax(ndi.sum(m,l,range(1,n+1))));m=ndi.binary_fill_holes(m)
 yy,xx=np.where(m);top=yy.min();bottom=yy.max()
 if body:
  # body video ground shadow sometimes joined to shoes; use darkest nonneutral pixels for bottom.
  d=rgb.mean(2)<135;rows=np.flatnonzero((m&d).sum(1)>5);bottom=rows[-1];center=np.median([np.mean(np.where(m[y])[0]) for y in range(top+int((bottom-top)*.05),top+int((bottom-top)*.18)) if m[y].sum()])
  scale=Hpix/(bottom-top);oy=(shape[0]-Hpix)/2
 else:
  # silhouette of head and neck top, same crown-to-chin H=520 source consensus.
  center=np.mean(np.where(m[top+150])[0]);scale=Hpix/520;oy=20
 A=np.array([[scale,0,shape[1]/2-center*scale],[0,scale,oy-top*scale]])
 src=cv2.warpAffine(rgb,A,(shape[1],shape[0]),borderMode=cv2.BORDER_CONSTANT,borderValue=tuple(bg.tolist()))
 mask=cv2.warpAffine(m.astype('uint8'),A,(shape[1],shape[0]),flags=cv2.INTER_NEAREST)>0
 return src,mask,{'frame':f,'sourceCrownY':int(top),'sourceBottomY':int(bottom),'centerX':float(center),'scale':float(scale)}
def contour(mask):return mask^ndi.binary_erosion(mask)
def overlay(src,mask,actual,wire=False):
 im=src.copy();im[contour(mask)]=[238,33,64];im[contour(actual['mask'])]=[25,145,235]
 if wire:im[actual['wire']]=[12,130,174]
 return im
def metric(a,b,roi=None):
 if roi:a=a[roi];b=b[roi]
 A,B=contour(a),contour(b);inter=(a&b).sum();union=(a|b).sum()
 if not A.any() or not B.any():return {}
 d0=ndi.distance_transform_edt(~A)[B];d1=ndi.distance_transform_edt(~B)[A];return {'iou':float(inter/union),'symmetricEdgePx':float((d0.mean()+d1.mean())/2)}
def board(rows,labels,fn,cols):
 h,w=rows[0][0].shape[:2];lh=25;im=Image.new('RGB',(w*cols,(h+lh)*len(rows)),'white');dr=ImageDraw.Draw(im)
 for iy,row in enumerate(rows):
  for ix,a in enumerate(row):
   im.paste(Image.fromarray(a),(ix*w,iy*(h+lh)));dr.text((ix*w+4,iy*(h+lh)+h+3),labels[iy][ix],fill='#151826')
 im.save(D/fn,quality=92)
