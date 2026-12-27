"""Fit a fixed symmetric anatomical displacement field on actual semantic
head topology. Use only accepted source-video cameras, keep cameras/pose
frozen, evaluate independent angular holdout. Reference pixels are never
embedded or used by runtime. This candidate is separate from old neutral.
"""
import argparse,json,sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
p=argparse.ArgumentParser();p.add_argument('mesh',type=Path);p.add_argument('video',type=Path);p.add_argument('calibration',type=Path);p.add_argument('out',type=Path);p.add_argument('--bound',type=float,default=.026);p.add_argument('--rear-weight',type=float,default=0);p.add_argument('--anterior-mask',action='store_true');p.add_argument('--rear-stability',type=float,default=0);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
repo=Path(__file__).resolve().parents[2];sys.path.insert(0,str(repo/'base/fitting'));from multiview import *
M=json.load(open(a.mesh));base=np.array(M['vertices'],float);F=M['faces'];E=unique_edges(F);C=json.load(open(a.calibration));cfg=C['config'];pose=C['common_pose'];frames=decode_local_video(a.video,360,640)
# local positions in canonical head H, symmetric anatomical X and front Z.
# Editable lower face, neck/mandible transition. Eye/forehead protected.
spec=[
 ('chin_center',[0,.047,.30],[.12,.061,.13],[1,2]),
 ('jaw_corner',[.20,.085,.205],[.12,.078,.13],[0,1,2]),
 ('lower_cheek',[.26,.20,.24],[.095,.085,.145],[0,1,2]),
 ('mouth_center',[0,.13,.36],[.105,.062,.1],[1,2]),
 ('nose_tip',[0,.248,.415],[.065,.062,.09],[1,2]),
 ('jaw_hinge',[.28,.075,.035],[.105,.095,.15],[0,1,2])]
if a.anterior_mask:spec.extend([('chin_side',[.105,.042,.24],[.060,.046,.12],[1,2]),('chin_front',[0,.025,.34],[.055,.052,.095],[1,2])])
zstart,zwidth=(.035,.22) if a.anterior_mask else (-.13,.16)
def sm(x):x=np.clip(x,0,1);return x*x*(3-2*x)
def basis(P):
 x,y,z=P.T;f=sm((.38-y)/.10)*sm((y+.13)/.18)*sm((z-zstart)/zwidth);B=[]
 for n,c,s,axes in spec:
  q=(np.c_[abs(x),y,z]-np.array(c))/np.array(s);w=f*np.exp(-.5*np.sum(q*q,axis=1))
  for k in axes:
   b=np.zeros(P.shape);b[:,k]=w*(np.tanh(x/.04) if k==0 else 1);B.append(b)
 return np.array(B)
B=basis(base);P0=physical_pose(base,pose)
V=[];O=[];Q=[]
for v in C['fit']+C['holdout']:
 yaw=(v['yaw_deg']+180)%360-180
 if abs(yaw)>110 and a.rear_weight<=0 and a.rear_stability<=0:continue
 o=extract_skin_edges(frames[v['frame']],range(470,635,5),cfg)
 if len(o)<16:continue
 # ROI clipping is not a silhouette observation.
 l=(cfg['skin_x_roi'][0]-cfg['image_center'][0])/cfg['head_height_px'];r=(cfg['skin_x_roi'][1]-cfg['image_center'][0])/cfg['head_height_px'];o=o[(o[:,1]>l+.008)&(o[:,2]<r-.008)]
 if len(o)<16:continue
 proj=project(P0,v['yaw_deg'],v['offset']);ef=edge_extent(proj,E,o[:,0]);q=[];edges=proj[E];xmin=edges[:,:,0].min(1);xmax=edges[:,:,0].max(1);ymin=edges[:,:,1].min(1);ymax=edges[:,:,1].max(1)
 for i,y in enumerate(o[:,0]):
  near=(ymax>=y-.07)&(ymin<=y+.07)
  near&=(((xmax>=ef[i,0]-.06)&(xmin<=ef[i,0]+.06))|((xmax>=ef[i,1]-.06)&(xmin<=ef[i,1]+.06)))
  q.append(E[near])
 if not all(len(x) for x in q):continue
 H=max(map(len,q));Q.append(np.stack([np.concatenate([x,np.repeat(x[:1],H-len(x),axis=0)]) for x in q]));V.append(v);O.append(o)
fit=[i for i,v in enumerate(V) if v['split']=='fit'];held=[i for i,v in enumerate(V) if v['split']=='holdout'];assert len(fit)>8 and len(held)>=5
bins=Counter(V[i]['angle_bin'] for i in fit)
def deform(q):return base+np.einsum('i,ijk->jk',q,B)
def extent(P,q,y):
 T=P[q];u=T[:,:,0];v=T[:,:,1];d=v[:,:,1]-u[:,:,1];t=(y[:,None]-u[:,:,1])/np.where(abs(d)>1e-10,d,1e-10);ok=(t>=0)&(t<=1)&(abs(d)>1e-10);x=u[:,:,0]+t*(v[:,:,0]-u[:,:,0]);return np.c_[np.min(np.where(ok,x,np.inf),1),np.max(np.where(ok,x,-np.inf),1)]
def res(q,indices,full=False):
 p=physical_pose(deform(q),pose);ret=[]
 for i in indices:
  v=V[i];o=O[i];z=project(p,v['yaw_deg'],v['offset']);ex=edge_extent(z,E,o[:,0]) if full else extent(z,Q[i],o[:,0]);x=ex-o[:,1:];assert np.isfinite(x).all();ret.append(x)
 return ret
initial=np.zeros(len(B));priorRes=res(initial,fit)
def fun(q):
 r=res(q,fit);rr=[]
 for x,i,prior in zip(r,fit,priorRes):
  k=np.sqrt(25/(x.size*bins[V[i]['angle_bin']]))
  if abs((V[i]['yaw_deg']+180)%360-180)>110:
   if a.rear_weight:rr.append(x.ravel()*k*a.rear_weight)
   if a.rear_stability:rr.append((x-prior).ravel()*k*a.rear_stability)
  else:rr.append(x.ravel()*k)
 return np.r_[*rr,.42*np.sqrt(len(fit))*q]
result=least_squares(fun,initial,bounds=(-a.bound,a.bound),loss='soft_l1',f_scale=.012,max_nfev=15)
P=deform(result.x);delta=np.linalg.norm(P-base,axis=1);report={'fit_views':len(fit),'held_views':len(held),'max_shift_H':float(delta.max()),'coeff':result.x.tolist(),'scope':'skin contour lower face; frozen calibrated cameras; no per-view deformation','rear_weight':a.rear_weight,'rear_stability':a.rear_stability,'metrics':{}}
for k,L in [('fit',fit),('held',held)]:
 b=res(initial,L,True);d=res(result.x,L,True);report['metrics'][k]={'before_H':float(np.mean(abs(np.concatenate(b)))),'after_H':float(np.mean(abs(np.concatenate(d)))),'frames':[dict(frame=V[i]['frame'],yaw=V[i]['yaw_deg'],before=float(np.mean(abs(u))),after=float(np.mean(abs(w)))) for i,u,w in zip(L,b,d)]}
config={'schema':'manju-fixed-face-field-v1','spec':[[n,c,s,axis] for n,c,s,axis in spec],'coeff':result.x.tolist(),'scope':'explicit smooth anatomical displacement; camera independent','z_mask':[zstart,zwidth]}
for k,ids in [('fit',fit),('held',held)]:
 for label,rule in [('face',lambda y:abs((y+180)%360-180)<=110),('rear',lambda y:abs((y+180)%360-180)>110)]:
  ii=[i for i in ids if rule(V[i]['yaw_deg'])]
  if ii:
   u=res(initial,ii,True);v=res(result.x,ii,True);report['metrics'][k][label]={'count':len(ii),'before_H':float(np.mean(abs(np.concatenate(u)))),'after_H':float(np.mean(abs(np.concatenate(v))))}
(a.out/'face-sculpt-controls.json').write_text(json.dumps(config,separators=(',',':')));(a.out/'fit-report.json').write_text(json.dumps(report,indent=2));(a.out/'head-candidate.json').write_text(json.dumps({'vertices':P.astype(np.float32).tolist(),'faces':F},separators=(',',':')));print(json.dumps(report,indent=2))
