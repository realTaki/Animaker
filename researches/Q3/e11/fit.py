"""Two arms on identical silhouette-only proxy geometry; train packet and camera only."""
import argparse,json,sys,time,hashlib
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull,QhullError
H=Path(__file__).resolve().parent;sys.path.insert(0,str(H/'frozen'))
from compositional_hair import camera_basis
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def project(X,yaw,scale,target):
 r,u,f=camera_basis(yaw,0);v=X-target
 x=np.floor(64+scale*(v@r)).astype(np.int32);y=np.floor(64-scale*(v@u)).astype(np.int32)
 return x,y,v@f
def support(cfg,mask,labels):
 n=128;span=cfg['span_m'];target=np.asarray(cfg['target_m']);g=(np.arange(n)+.5-n/2)*span/n
 X=np.stack(np.meshgrid(g,g,g,indexing='ij'),-1).reshape(-1,3)+target
 flat=np.arange(len(X));yaws=cfg['fit_yaws'];scale=cfg['fit_scale_px_per_m']
 for i,y in enumerate(yaws):
  x,z,d=project(X,y,scale,target);valid=(x>=0)&(x<128)&(z>=0)&(z<128);keep=valid.copy();keep[valid]=mask[i,z[valid],x[valid]]
  X=X[keep];flat=flat[keep]
 assert len(X)>0
 visits=[];voting=[];per=[]
 for i,y in enumerate(yaws):
  x,z,d=project(X,y,scale,target);pix=z*128+x
  order=np.lexsort((flat,-d,pix));p=order[np.r_[True,np.diff(pix[order])!=0]]
  v=labels[i,z[p],x[p]];assert (v>0).all()
  visits.append(p);voting.append(v);per.append({'view':i+1,'mask_pixels':int(mask[i].sum()),'frontmost_proxy_pixels':len(p),'coverage':float(len(p)/mask[i].sum())})
 all_idx=np.concatenate(visits);all_v=np.concatenate(voting)
 ids,inverse=np.unique(all_idx,return_inverse=True);votes=np.zeros((len(ids),7),np.int32);np.add.at(votes,(inverse,all_v.astype(int)-1),1)
 modal=np.argmax(votes,axis=1)+1
 rec={'voxel_grid':n,'occupied_voxels':len(X),'unique_frontmost_support_points':len(ids),'all_view_observations':len(all_idx),'point_label_conflict_count':int(((votes>0).sum(1)>1).sum()),'multi_view_support_count':int((votes.sum(1)>1).sum()),'modal_id_counts':np.bincount(modal,minlength=8)[1:].tolist(),'per_view':per}
 return X[ids],modal,rec
def farthest(P,cap):
 if len(P)<=cap:return np.arange(len(P))
 z=((P-P.mean(0))**2).sum(1);sel=[int(np.argmax(z))];dist=((P-P[sel[0]])**2).sum(1);dist[sel[0]]=-1
 while len(sel)<cap:
  a=int(np.argmax(dist));sel.append(a);dist=np.minimum(dist,((P-P[a])**2).sum(1));dist[sel]=-1
 return np.asarray(sel)
def spatial(P,k=7):
 init=farthest(P,k);cent=P[init].copy()
 for _ in range(12):
  d=((P[:,None]-cent[None])**2).sum(2);L=np.argmin(d,axis=1)
  for i in range(k):
   if np.any(L==i):cent[i]=P[L==i].mean(0)
 return np.argmin(((P[:,None]-cent[None])**2).sum(2),axis=1)+1
def envelope(P,labels):
 records=[];parts=[];group_ids=[]
 for lab in range(1,8):
  q=P[labels==lab];S=q[farthest(q,120)] if len(q) else q;rec={'id':lab,'support_points':len(q),'sampled_points':len(S),'triangles':0,'admissible':False}
  if len(S)>=4 and np.linalg.matrix_rank(S-S.mean(0))==3:
   try:hull=ConvexHull(S)
   except QhullError:rec['failure']='qhull error'
   else:
    t=S[hull.simplices].copy();n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);switch=(n*hull.equations[:,:3]).sum(1)<0;t[switch]=t[switch][:,[0,2,1]]
    assert len(t)<=2*len(S)-4 and np.isfinite(t).all()
    parts.append(t);group_ids.extend([lab]*len(t));rec.update(triangles=len(t),hull_vertices=len(hull.vertices),admissible=True)
  else:rec['failure']='fewer than four noncoplanar support samples'
  records.append(rec)
 T=np.concatenate(parts) if parts else np.empty((0,3,3));G=np.array(group_ids,np.uint8);assert len(T)<=1652
 return T,G,records
def export(p,T,G):
 with p.open('x') as f:
  i=1
  for g in range(1,8):
   q=T[G==g]
   if len(q):
    f.write(f'o group_{g}\ng group_{g}\n')
    for t in q:
     for v in t:f.write('v %.9f %.9f %.9f\n'%tuple(v))
     f.write(f'f {i} {i+1} {i+2}\n');i+=3
p=argparse.ArgumentParser();p.add_argument('--packet',type=Path,required=True);p.add_argument('--camera',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
cfg=json.loads(a.camera.read_text());packet=np.load(a.packet,allow_pickle=False);mask=packet['mask128'];label=packet['visible_id128'];assert mask.shape==label.shape==(6,128,128) and np.array_equal(mask,label>0) and set(np.unique(label))<=set(range(8))
assert not a.out.exists();a.out.mkdir(mode=0o700);t=time.perf_counter();P,modal,rec=support(cfg,mask,label);sp=time.perf_counter()-t
np.save(a.out/'proxy-points.npy',P,allow_pickle=False);rec.update(packet_sha256=sha(a.packet),camera_sha256=sha(a.camera),proxy_points_sha256=sha(a.out/'proxy-points.npy'),shared_proxy_wall_sec=sp)
for arm in ('spatial','visible'):
 d=a.out/arm;d.mkdir(mode=0o700);t=time.perf_counter();L=spatial(P) if arm=='spatial' else modal.copy();group_t=time.perf_counter()-t;t=time.perf_counter();T,G,rs=envelope(P,L);hull_t=time.perf_counter()-t
 assert len(T)>0
 np.save(d/'triangles.npy',T,allow_pickle=False);np.save(d/'group-id.npy',G,allow_pickle=False);export(d/'model.obj',T,G)
 receipt={'arm':arm,'grouping_wall_sec':group_t,'hull_wall_sec':hull_t,'fixed_k':7,'fixed_samples_cap_per_group':120,'triangle_ceiling':1652,'groups':rs,'triangles':len(T),'proxy_points_sha256':rec['proxy_points_sha256'],'triangle_sha256':sha(d/'triangles.npy'),'group_ids_sha256':sha(d/'group-id.npy'),'obj_sha256':sha(d/'model.obj'),'grouping_distance_evals':int(len(P)*7*13) if arm=='spatial' else 0}
 (d/'fit.json').write_text(json.dumps(receipt,indent=2,sort_keys=True,allow_nan=False)+'\n')
 print(arm,receipt,flush=True)
(a.out/'support.json').write_text(json.dumps(rec,indent=2,sort_keys=True,allow_nan=False)+'\n')
print('shared',rec,flush=True)
