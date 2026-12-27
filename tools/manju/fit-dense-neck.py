"""Role adapter: robust dense lower-skin sculpture on explicit L2 vertices.
All chosen camera transforms stay frozen, including angular holdouts.
"""
import argparse,json,sys,base64
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
p=argparse.ArgumentParser();p.add_argument('mesh',type=Path);p.add_argument('refined',type=Path);p.add_argument('video',type=Path);p.add_argument('calibrated',type=Path);p.add_argument('out',type=Path);p.add_argument('--evals',type=int,default=16);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
repo=Path(__file__).resolve().parents[2];sys.path.insert(0,str(repo/'base'/'fitting'))
from multiview import *
from mesh_fit import *
asset=json.loads(a.mesh.read_text());P=np.asarray(asset['vertices']);F=asset['faces'];base=np.fromfile(a.refined,dtype='<f4').reshape(-1,3).astype(float);cam=json.loads(a.calibrated.read_text());cfg=cam['config'];pose=cam['common_pose'];views=cam['fit']+cam['holdout']
assert len(cam['fit'])>=12 and len(cam['holdout'])>=5,'insufficient high-confidence distinct angular observations'
W1,F1=catmull_clark_map(len(P),F);W2,F2=catmull_clark_map(W1.shape[0],F1);W=W2@W1;assert W.shape[0]==len(base)
E=unique_edges(F2);roles=cfg.get('editable_lower_rings',['neck-column','neck-root','underchin','mandible','head-blend','head-junction']);G,free=semantic_mirror_controls(asset,roles)
# Preserve the restored upper face detail. The explicit high-level vertex
# displacement is induced by editable low slots and dies out before eye region.
t=np.clip((base[:,1]-.19)/.085,0,1);fade=(1-t*t*(3-2*t))[:,None]
def change(q):return (G@q).reshape(-1,3)
def deform(q):return base+(W@change(q))*fade
frames=decode_local_video(a.video,cfg['image_width']//2,cfg['image_height']//2);O=[]
for v in views:
 ay=abs((v['yaw_deg']+180)%360-180)
 start=590 if ay<20 else 578 if ay<67 or ay>145 else 548
 O.append(extract_skin_edges(frames[v['frame']],range(start,663,7),cfg))
valid=[i for i,o in enumerate(O) if len(o)>=6]
fidx=[i for i in valid if views[i]['split']=='fit'];hidx=[i for i in valid if views[i]['split']=='holdout']
assert len(fidx)>=12 and len(hidx)>=5
pos=physical_pose(base,pose);cands=[]
for i,v in enumerate(views):
 proj=project(pos,v['yaw_deg'],v['offset'])
 if len(O[i])==0:cands.append(None);continue
 ys=O[i][:,0];B=proj[E];ymn=B[:,:,1].min(1);ymx=B[:,:,1].max(1)
 q=E[(ymx>=ys.min()-.065)&(ymn<=ys.max()+.065)];B=proj[q]
 xmn=B[:,:,0].min(1);xmx=B[:,:,0].max(1);ymn=B[:,:,1].min(1);ymx=B[:,:,1].max(1)
 prior=edge_extent(proj,q,ys);blocks=[]
 for j,y in enumerate(ys):
  near=(ymx>=y-.055)&(ymn<=y+.055)
  ok=near&(((xmx>=prior[j,0]-.065)&(xmn<=prior[j,0]+.065))|((xmx>=prior[j,1]-.065)&(xmn<=prior[j,1]+.065)))
  b=q[ok];assert len(b)>0;blocks.append(b)
 maxN=max(len(b) for b in blocks)
 cands.append(np.stack([np.concatenate([b,np.repeat(b[:1],maxN-len(b),axis=0)]) for b in blocks]))
print('eligible fit/holdout',len(fidx),len(hidx),'median row candidate edges',np.median([cands[i].shape[1] for i in valid]),flush=True)
def limited_extent(proj,edges,ys):
 B=proj[edges];A,B=B[:,:,0],B[:,:,1];d=B[:,:,1]-A[:,:,1];t=(ys[:,None]-A[:,:,1])/np.where(abs(d)>1e-9,d,1e-9)
 ok=(t>=0)&(t<=1)&(abs(d)>1e-9);x=A[:,:,0]+t*(B[:,:,0]-A[:,:,0])
 return np.c_[np.min(np.where(ok,x,np.inf),axis=1),np.max(np.where(ok,x,-np.inf),axis=1)]
def residual(q,inds,exact=False):
 pp=physical_pose(deform(q),pose);vals=[]
 for i in inds:
  o=O[i];v=views[i];proj=project(pp,v['yaw_deg'],v['offset'])
  g=edge_extent(proj,E,o[:,0]) if exact else limited_extent(proj,cands[i],o[:,0]);vals.append((g-o[:,1:]).ravel())
 return vals
def reg(q):
 d=change(q);rows=np.array([d[asset['semanticRings'][name]] for name in roles])
 s=np.sqrt(len(fidx)/5)
 return s*np.r_[.36*q,.48*(np.roll(rows,1,axis=1)-2*rows+np.roll(rows,-1,axis=1)).ravel(),.42*np.diff(rows,n=2,axis=0).ravel()]
from collections import Counter
bins=Counter(views[i]['angle_bin'] for i in fidx)
def fun(q):
 vv=residual(q,fidx);return np.r_[*[x*np.sqrt(26/(len(x)*bins[views[i]['angle_bin']])) for x,i in zip(vv,fidx)],reg(q)]
zero=np.zeros(len(free));bound=np.array([.022 if k==1 else .036 for _,_,k in free])
fit=least_squares(fun,zero,bounds=(-bound,bound),loss='soft_l1',f_scale=.017,max_nfev=a.evals)
new=deform(fit.x);delta=np.linalg.norm(new-base,axis=1);assert np.max(delta[base[:,1]>=.276],initial=0)<1e-8
report={'count_fit':len(fidx),'count_holdout':len(hidx),'termination':fit.message,'nfev':fit.nfev,'fixed_pose':pose,'position_shift_max_H':float(delta.max()),'metrics':{}}
for k,inds in [('fit',fidx),('holdout',hidx)]:
 before=residual(zero,inds,True);after=residual(fit.x,inds,True)
 report['metrics'][k]={'before_mae_H':float(np.mean(abs(np.concatenate(before)))),'after_mae_H':float(np.mean(abs(np.concatenate(after)))),'by_frame':[dict(frame=views[i]['frame'],yaw_deg=views[i]['yaw_deg'],before=float(np.mean(abs(b))),after=float(np.mean(abs(c)))) for i,b,c in zip(inds,before,after)]}
(a.out/'dense-refined.f32').write_bytes(new.astype('<f4').tobytes())
(a.out/'dense-position.mjs').write_text('// Explicit dense-view neck sculpt level-2 positions, float32 LE.\nexport const DENSE_POSITIONS = '+json.dumps(base64.b64encode(new.astype('<f4').tobytes()).decode())+';\n')
out=dict(asset);out['vertices']=(P+change(fit.x)).round(8).tolist();(a.out/'dense-coarse.json').write_text(json.dumps(out,separators=(',',':')))
(a.out/'dense-fit-report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
