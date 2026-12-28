"""Observation-only amendment wrapper around exact original design and fit.
No changes to weight rule, triangulation, candidate rig, pose/held evaluator or acceptance.
"""
import json,time
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_dilation
from scipy.interpolate import PchipInterpolator
import fit,design
from common import C,ROOT,sha,project,cam,unit,dump
from observe_v2 import NEW
QCOUNTS={'neck_trials':0,'station_support_queries':0,'radial_ray_queries':0,'projection_point_queries':0}
NECK={}

def read_train_v2(path):
 import json
 old=path.parent/'train';rig,A,masks=design.read_train(old);r=json.loads((path/'manifest.json').read_text())
 assert r['original_train_manifest_sha256']==sha(old/'manifest.json') and r['amendment_sha256']==sha(ROOT/'observation-amendment.md') and r['amendment_code_manifest_sha256']==sha(ROOT/'amendment.sha256') and r['extra_train_views']==NEW and r['original_train_views']==C['train_views']
 for i in range(4):
  f=path/f'mask-extra-{i}.npy';assert sha(f)==r['files'][f.name];m=np.load(f,allow_pickle=False);assert m.shape==(C['train_size'],)*2 and m.dtype==bool
  masks.append(binary_dilation(m,iterations=1))
 return rig,A,masks

def station_support(p,t,masks,idx):
 QCOUNTS['station_support_queries']+=1
 views=C['train_views']+NEW;S=C['train_size'];rad=np.arange(C['radial_max_mm']+1,dtype=float);data=[];flags=[]
 # Explicit check that all used views include the station origin.
 origin=[]
 for k in idx:
  xy=np.floor(project(p[None],views[k],S)[0,:2]).astype(int)
  origin.append(bool((xy>=0).all()and (xy<S).all()and masks[k][xy[1],xy[0]]))
 f,s,_=design.frame_from_dir(t)
 for ang in np.linspace(0,2*np.pi,8,endpoint=False):
  QCOUNTS['radial_ray_queries']+=1
  q=p+rad[:,None]*(np.cos(ang)*f+np.sin(ang)*s);occupied=np.ones(len(q),bool)
  for k in idx:
   QCOUNTS['projection_point_queries']+=len(q)
   pr=project(q,views[k],S);xy=np.floor(pr[:,:2]).astype(int);good=(xy>=0).all(1)&(xy<S).all(1);z=np.zeros(len(q),bool);z[good]=masks[k][xy[good,1],xy[good,0]];occupied&=z
  j=np.flatnonzero(~occupied);ok=bool(len(idx)>=4 and occupied[0] and len(j) and j[0]>=2);data.append(float(j[0]-1)if ok else np.nan);flags.append(ok)
 return np.array(data),np.array(flags),origin
def centers_for_neck(A,top):
 # Same original anatomical spline construction, dropping a landmark only if beyond selected upper endpoint.
 hip=A['hips'];legs=[A['leftUpperLeg'],A['rightUpperLeg']]
 y0=hip[1]-.35*(hip[1]-np.mean([x[1]for x in legs]));base=hip.copy();base[1]=y0
 nodes=[base,A['spine'],A['chest'],A['upperChest'],A['neck']]
 if A['head'][1]<top[1]-1e-8:nodes.append(A['head'])
 nodes.append(top);spine=np.stack(nodes);y=spine[:,1];assert np.all(np.diff(y)>0)
 f=PchipInterpolator(y,spine,axis=0);ty=y0+(top[1]-y0)*np.array(C['torso_control_t']);return f(ty)
def ray_profiles_v2(A,masks):
 global NECK
 ctr=design.control_centers(A);axis=unit(A['head']-A['neck']);length=float(np.linalg.norm(A['head']-A['neck']));top=A['head']+.25*(A['head']-A['neck']);passes=0;selected=None;attempts=[];t0=time.monotonic()
 for off in range(int(np.floor(.6*length))+1):
  q=top-axis*off
  if q[1]<=A['neck'][1]:break
  cp=centers_for_neck(A,q);d=design.path_dir(cp)[-1];QCOUNTS['neck_trials']+=1;r,valid,origin=station_support(cp[-1],d,masks,list(range(6)))
  ok=all(origin) and int(valid.sum())>=6;attempts.append({'offset_mm':off,'support':int(valid.sum()),'all_original_six_origin_foreground':all(origin),'qualification':ok})
  passes=passes+1 if ok else 0
  if passes==3:selected=cp;break
 NECK={'search_attempts':attempts,'selected_offset_mm':None if selected is None else attempts[-1]['offset_mm'],'elapsed_s':time.monotonic()-t0,'rule':'Known anatomical axis from original endpoint, 1mm offsets, ≤0.6*neck-head length, first run three consecutive valid, choose third. No donor boundary coordinates.'}
 if selected is None:
  return {},{'neck_endpoint_unobservable':NECK,'query_counts':dict(QCOUNTS)}
 ctr['torso']=selected;out={};diag={}
 views=C['train_views']+NEW
 for region,P in ctr.items():
  Dt=design.path_dir(P);data=[];valid=[];rosters=[]
  for p,t in zip(P,Dt):
   idx=list(range(6))
   if region.startswith('arm.'):
    idx=[i for i,v in enumerate(views)if abs(cam(v,C['train_size'])[0][2]@t)<=.55]
    rays=[cam(views[k],C['train_size'])[0][2]for k in idx]
    if len(idx)<4 or not any(abs(x@y)<=np.cos(np.deg2rad(30))for x in rays for y in rays):
     rosters.append({'eligible_view_indices':idx,'eligible_views':[views[k]for k in idx],'axis_diversity_gate':False});data.append(np.full(8,np.nan));valid.append(np.zeros(8,bool));continue
   row,flags,origin=station_support(p,t,masks,idx)
   rosters.append({'eligible_view_indices':idx,'eligible_views':[views[k]for k in idx],'origin_foreground':origin,'axis_diversity_gate':True});data.append(row);valid.append(flags)
  data=np.array(data);valid=np.array(valid);bad=int((~valid).sum())
  diag[region]={'supports':valid.tolist(),'missing':bad,'rays':int(valid.size),'minimum_station_support':int(valid.sum(1).min()),'camera_rosters':rosters}
  if bad/valid.size>C['ray_max_failure_fraction'] or np.any(valid.sum(1)<C['port_min_support']):continue
  for j,row in enumerate(data):
   k=np.flatnonzero(valid[j]);data[j]=np.interp(np.arange(8),np.r_[k[-1]-8,k,k[0]+8],np.r_[row[k[-1]],row[k],row[k[0]]])
  out[region]=(P,Dt,data)
 diag['neck_endpoint_search']=NECK;diag['query_counts']=dict(QCOUNTS)
 return out,diag
if __name__=='__main__':
 # Only the two training-observation interfaces are replaced. Original fit code, construction, weight,
 # exact protected interface checks, artifact freeze, export and held evaluator remain identical.
 fit.read_train=read_train_v2;fit.ray_profiles=ray_profiles_v2;fit.main()
