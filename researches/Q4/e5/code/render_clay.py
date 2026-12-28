"""Deterministic actual raw GLB indexed clay and depth-visible wire, fixed bind-space cameras."""
import argparse,json,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from glb_io import *
D=360
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-20)
def norm(P,F):
 t=P[F];g=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);n=np.zeros_like(P)
 for k in range(3):np.add.at(n,F[:,k],g)
 return unit(n)
def render(P,F,yaw,pitch,target,scale,wire=False):
 N=norm(P,F);a,e=np.deg2rad([yaw,pitch]);eye=np.array([np.sin(a)*np.cos(e),np.sin(e),np.cos(a)*np.cos(e)]);rt=unit(np.cross([0,1,0],eye));up=np.cross(eye,rt);u=(P-target);Q=np.c_[u@rt/scale*D+D/2,D/2-u@up/scale*D,u@eye]
 tri=Q[F];zbuf=np.full((D,D),-np.inf);nr=np.zeros((D,D,3));t0=tri.min(1);t1=tri.max(1)
 active=np.flatnonzero((t0[:,0]<D)&(t1[:,0]>=0)&(t0[:,1]<D)&(t1[:,1]>=0))
 for k in active:
  A,B,C=tri[k];lo=np.maximum(np.floor(t0[k,:2]).astype(int),0);hi=np.minimum(np.ceil(t1[k,:2]).astype(int),[D-1,D-1]);x0,y0=lo;x1,y1=hi
  if x1<x0 or y1<y0:continue
  v1=B-A;v2=C-A;det=v1[0]*v2[1]-v1[1]*v2[0]
  if abs(det)<1e-14:continue
  xx,yy=np.meshgrid(np.arange(x0,x1+1)+.5,np.arange(y0,y1+1)+.5);dx,dy=xx-A[0],yy-A[1];u=(dx*v2[1]-dy*v2[0])/det;v=(v1[0]*dy-v1[1]*dx)/det;w=1-u-v;z=A[2]+u*v1[2]+v*v2[2];roi=zbuf[y0:y1+1,x0:x1+1];ok=(u>=-1e-10)&(v>=-1e-10)&(w>=-1e-10)&(z>roi)
  if not ok.any():continue
  roi[ok]=z[ok];nr[y0:y1+1,x0:x1+1][ok]=np.c_[w[ok],u[ok],v[ok]]@N[F[k]]
 mask=np.isfinite(zbuf);n=unit(nr[mask]);n=np.where((n@eye)[:,None]<0,-n,n);L=unit(np.array([-.35,.75,.8]));bright=.4+.6*np.maximum(0,n@L);img=np.full((D,D,3),[31,36,47],np.uint8);img[mask]=np.rint(bright[:,None]*[218,211,200]).astype(np.uint8)
 if wire:
  E=np.unique(np.sort(np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]),axis=1),axis=0)
  for i,j in E:
   x,y=Q[i],Q[j];l=max(2,int(np.linalg.norm(x[:2]-y[:2])*2)+1);t=x+np.linspace(0,1,l)[:,None]*(y-x);xx=np.floor(t[:,0]).astype(int);yy=np.floor(t[:,1]).astype(int);ok=(xx>=0)&(yy>=0)&(xx<D)&(yy<D);xx,yy,z=xx[ok],yy[ok],t[ok,2];ok=np.isfinite(zbuf[yy,xx])&(z>=zbuf[yy,xx]-.001/2)
   img[yy[ok],xx[ok]]=[55,65,81]
 return Image.fromarray(img)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--source',type=Path,required=True);a=ap.parse_args();fr=json.load(open(ROOT/'candidate'/'freeze.json'));assert all(sha(ROOT/k)==v for k,v in fr['files'].items())
 out=ROOT/'evaluation';out.mkdir(exist_ok=True);img=Image.new('RGB',(3*225+160,8*230+60),(25,30,41));dr=ImageDraw.Draw(img);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',15);bold=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',18);dr.text((8,9),'Q4/e5 | Actual native head: source 17,904T / A and B 4,476T',font=bold,fill='white')
 settings=[('Front clay',0,0,0.,False,False),('Oblique clay',47,0,0.,False,False),('Side clay',-83,0,0.,False,False),('Front actual wire',0,0,0.,True,False),('Oblique actual wire',47,0,0.,True,False),('Mouth neutral',17,12,0.,False,True),('Mouth native .48',17,12,.48,False,True),('Mouth native 1',17,12,1.,False,True)]
 rec=[]
 for i,(arm,path) in enumerate([('source',a.source),('A',ROOT/'candidate'/'A-actual.glb'),('B',ROOT/'candidate'/'B-actual.glb')]):
  j,b=read(path);n,p,A,F,T=head(j,b);P=A['POSITION'].astype(float);D0=T['POSITION'].astype(float);F=F.astype(int)
  dr.text((160+i*225+8,35),{'source':'Actual R194','A':'A | generic QEM','B':'B | semantic cage'}[arm],font=font,fill='white')
  for k,(label,yaw,pitch,w,wire,zoom) in enumerate(settings):
   target=np.array([0,1.48,.075]) if zoom else np.array([0,1.55,.015]);scale=.105 if zoom else .25;q=render(P+w*D0,F,yaw,pitch,target,scale,wire);img.paste(q.resize((220,220),Image.Resampling.LANCZOS),(160+i*225,60+k*230));dr.text((8,60+k*230+95),label,font=font,fill='white')
   rec.append(dict(arm=arm,actualGLBSHA=sha(path),settings=label,weight=w,yaw=yaw,pitch=pitch,actualTriangleCount=len(F)))
  print('clay',arm,flush=True)
 img.save(out/'actual-clay-wire.jpg',quality=93);(out/'clay-render-receipt.json').write_text(json.dumps(dict(scope='Actual raw P/I and Lips_part relative morph, software geometry normal clay/wire; no texture or rig deformation in diagnostic',rows=rec),indent=2))
if __name__=='__main__':main()
