"""Reusable local-video camera/contour calibration for one explicit mesh.

Model pose and camera scale are shared; per-frame yaw and small translation
are bounded by observed trajectory priors. Raw frame pixels never deform.
Only observed contours and clearly visible landmarks enter the estimator.
"""
from __future__ import annotations
import subprocess as sp
from pathlib import Path
from math import atan2
import json
import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares

def load_obj(path):
 verts=[];faces=[]
 for line in Path(path).read_text().splitlines():
  q=line.split()
  if not q:continue
  if q[0]=='v':verts.append([float(x) for x in q[1:4]])
  elif q[0]=='f':faces.append([int(x.split('/')[0])-1 for x in q[1:]])
 return np.asarray(verts),faces

def unique_edges(faces):
 return np.asarray(sorted(set(tuple(sorted([x,f[(i+1)%len(f)]])) for f in faces for i,x in enumerate(f))),dtype=np.int32)

def decode_local_video(path,width,height):
 data=sp.check_output(['ffmpeg','-v','error','-i',str(path),'-map','0:v:0','-vf',f'scale={width}:{height}','-f','rawvideo','-pix_fmt','rgb24','-threads','1','-'])
 return np.frombuffer(data,np.uint8).reshape(-1,height,width,3)

def physical_pose(vertices,pose,neck_blend=(-.34,.02)):
 # Coordinates are chin-to-crown units, +Y up, +Z front. The head has
 # one rigid tilt, the neck smoothly follows to the stationary shoulder.
 x=np.asarray(vertices);p=x.copy();p[:,1]-=.5
 roll,pitch=np.deg2rad([pose['roll_deg'],pose['pitch_deg']])
 c,s=np.cos(roll),np.sin(roll);ca,sa=np.cos(pitch),np.sin(pitch)
 R=np.array([[c,-s,0],[s,c,0],[0,0,1]])@np.array([[1,0,0],[0,ca,-sa],[0,sa,ca]])
 t=np.clip((x[:,1]-neck_blend[0])/(neck_blend[1]-neck_blend[0]),0,1);t=t*t*(3-2*t)
 return (p+(p@R.T-p)*t[:,None])*pose['scale']

def project(pos,yaw,offset):
 a=np.deg2rad(yaw);c,s=np.cos(a),np.sin(a);dx,dy=offset
 return np.c_[pos[:,0]*c-pos[:,2]*s+dx,pos[:,1]+dy]

def edge_extent(projected,edges,ys):
 ys=np.asarray(ys,float)
 b=projected[edges];a,b=b[:,0],b[:,1];d=b[:,1]-a[:,1];t=(ys[None,:]-a[:,1,None])/np.where(abs(d[:,None])>1e-9,d[:,None],1e-9)
 ok=(t>=0)&(t<=1)&(abs(d[:,None])>1e-9);x=a[:,0,None]+t*(b[:,0,None]-a[:,0,None])
 return np.c_[np.min(np.where(ok,x,np.inf),axis=0),np.max(np.where(ok,x,-np.inf),axis=0)]

def extract_outline(frame,rows,cfg):
 h,w=frame.shape[:2];S=w/cfg['image_width'];mid=np.asarray(cfg['image_center'])*S;H=cfg['head_height_px']*S
 ar=frame.astype(float);out=[]
 for Y in rows:
  yy=round(Y*S);vv=[]
  for y in range(yy-1,yy+2):
   if not 0<=y<h:continue
   line=ar[y];pad=max(8,round(26*S));bg=np.median(np.vstack((line[:pad],line[-pad:])),axis=0)
   xs=np.flatnonzero((np.linalg.norm(line-bg,axis=1)>cfg['outline_contrast'])|(line.max(axis=1)<cfg['outline_dark']))
   if len(xs)>=2 and xs[-1]-xs[0]>40*S:vv.append((xs.min(),xs.max()))
  if vv:out.append(((mid[1]-yy)/H,*((np.median(vv,axis=0)-mid[0])/H)))
 return np.asarray(out)

def extract_skin_edges(frame,rows,cfg):
 h,w=frame.shape[:2];S=w/cfg['image_width'];mid=np.array(cfg['image_center'])*S;H=cfg['head_height_px']*S
 ar=frame.astype(int);r,g,b=ar.transpose(2,0,1);t=cfg['skin_threshold'];mask=(r-g>t['r_g'])&(r-b>t['r_b'])&(r>t['r_min']);out=[]
 for Y in rows:
  yy=round(Y*S);vv=[]
  for y in range(yy-1,yy+2):
   if not 0<=y<h:continue
   ix=np.flatnonzero(ndimage.binary_closing(mask[y],structure=np.ones(max(3,round(9*S)))))
   L,R=np.asarray(cfg['skin_x_roi'])*S;ix=ix[(ix>=L)&(ix<=R)]
   if len(ix)>max(10,round(25*S)):vv.append([ix.min(),ix.max()])
  if vv:out.append(((mid[1]-yy)/H,*((np.median(vv,axis=0)-mid[0])/H)))
 return np.asarray(out)

def extract_iris(frame,cfg):
 h,w=frame.shape[:2];S=w/cfg['image_width'];H=cfg['head_height_px']*S;mx,my=np.array(cfg['image_center'])*S
 q=frame.astype(int);r,g,b=q.transpose(2,0,1);t=cfg['iris_threshold'];m=(r-g>t['r_g'])&(b-g>t['b_g'])&(b-g<t['b_g_max'])&(r-b>t['r_b'])
 l,top,rr,bot=np.round(np.asarray(cfg['iris_roi'])*S).astype(int);m[:top]=False;m[bot:]=False;m[:,:l]=False;m[:,rr:]=False
 cc,n=ndimage.label(m);o=[]
 for i,sl in enumerate(ndimage.find_objects(cc),1):
  if sl is None:continue
  y,x=np.where(cc[sl]==i);A=len(x);ww=sl[1].stop-sl[1].start;hh=sl[0].stop-sl[0].start
  if A<max(18,200*S*S) or ww<max(3,8*S) or hh<max(4,18*S):continue
  o.append(dict(x=(float(x.mean()+sl[1].start)-mx)/H,y=(my-float(y.mean()+sl[0].start))/H,area=A))
 o=sorted(o,key=lambda x:-x['area'])[:2]
 if len(o)>1 and o[1]['area']<.22*o[0]['area']:o=o[:1]
 return sorted(o,key=lambda x:x['x'])

def calibration(frame,index,prior,positions,edges,eye_points,cfg):
 O=extract_outline(frame,cfg['camera_rows'],cfg)
 if len(O)<.75*len(cfg['camera_rows']):return {'frame':index,'prior_yaw':prior,'accepted':False,'reason':'insufficient upper contour'}
 eyes=extract_iris(frame,cfg);signed_prior=(prior+180)%360-180;expects_two=abs(signed_prior)<62
 side_rows=extract_outline(frame,cfg.get('camera_anterior_rows',[]),cfg) if 25<abs(signed_prior)<108 else np.empty((0,3))
 ys=np.r_[O[:,0],side_rows[:,0]]
 candidate_edges=edges[(positions[edges][:,:,1].max(axis=1)>=ys.min()-.08)&(positions[edges][:,:,1].min(axis=1)<=ys.max()+.08)]
 # A detected iris may be occluded or partly covered; use its center only
 # as a soft anchor. Never require a far-eye center in profile.
 def evaluate(q):
  yaw,dx,dy=q;proj=project(positions,yaw,[dx,dy]);pred=edge_extent(proj,candidate_edges,ys);cont=(pred[:len(O)]-O[:,1:]).ravel()
  if len(side_rows):
   side=1 if signed_prior<0 else 0;secondary=(pred[len(O):,side]-side_rows[:,1+side])*.58;cont=np.r_[cont,secondary]
  if not np.isfinite(cont).all():return np.full(cont.shape,1.0),np.array([])
  lm=[]
  pe=project(eye_points,yaw,[dx,dy])
  if len(eyes)==2 and expects_two:
   tgt=np.array([[e['x'],e['y']] for e in eyes]);pm=pe[np.argsort(pe[:,0])]
   lm=(pm-tgt)*np.array([1.0,.7])
  elif len(eyes) and 49<abs(signed_prior)<105:
   tgt=np.array([eyes[0]['x'],eyes[0]['y']]);pi=1 if signed_prior>0 else 0;lm=(pe[pi]-tgt)*np.array([.8,.5])
  return cont,np.asarray(lm).ravel()
 def f(q):
  cont,lm=evaluate(q);return np.r_[cont,lm, .0019*(q[0]-prior),.25*q[1],.25*q[2]]
 b=cfg['yaw_bound_deg'];shift=cfg['frame_translation_bound_H']
 fit=least_squares(f,[prior,0,0],bounds=([prior-b,-shift,-shift],[prior+b,shift,shift]),loss='soft_l1',f_scale=.020,max_nfev=24)
 cont,lm=evaluate(fit.x);mae=float(np.mean(abs(cont)));eye=float(np.mean(abs(lm))) if len(lm) else None;at_bound=abs(fit.x[0]-prior)>b-.25
 # Real landmark visibility rejects generated bad/transitional frames,
 # not models with an inconvenient score. Some near-rear poses have no
 # iris, so they are calibrated by silhouette and trajectory alone.
 good=(mae<cfg['max_camera_edge_mae_H'] and (eye is None or eye<cfg['max_eye_anchor_error_H']) and not at_bound)
 return dict(frame=index,prior_yaw=prior,yaw_deg=float(fit.x[0]),offset=fit.x[1:].tolist(),camera_edge_mae_H=mae,eye_anchor_error_H=eye,iris_components=len(eyes),yaw_bound=bool(at_bound),accepted=bool(good),reason='accepted' if good else 'upper-contour/landmark/trajectory inconsistency')
