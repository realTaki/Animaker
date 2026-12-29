from pathlib import Path
import os
import sys,time,json,hashlib
import numpy as np
R=Path(os.environ['ANIMAKE_REPO']).resolve();sys.path.insert(0,str(R/'base/qa'));from render_views import Camera,raster
D=Path(__file__).resolve().parent;T=D/'train';sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for l in (D/'prereg-precode.sha256').read_text().splitlines():h,p=l.split('  ',1);assert sha(D/p)==h
q=json.load(open(T/'packet.json'));assert all(sha(T/k)==v for k,v in q['files'].items());cam=q['camera'];S=cam['S'];z=np.load(T/'scaffold.npz');P=z['base_points'];F=z['faces'];M=z['modes'];assert M.shape==(210,12) and q['scaffold']['input_true_interior_vertex_count']==0
V=[(Camera(cam['center_m'],cam['span_m'],yaw,0,size=(S,S)),np.load(T/f'view-{yaw}.npz'))for yaw in [180,135,90]]
# Fit may read only scaffold, private measured source masks + fixed carrier visibility/depth. No true target payload paths opened.
def iou(a,b):
 d=np.count_nonzero(a|b);return np.count_nonzero(a&b)/d if d else 1.
def score(x,arm):
 Q=P+M@x.reshape(12,3);tri=Q[F];ar=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)*.5
 pen=.015*np.mean((x/.006)**2)+.12*np.mean(ar<1e-8)
 if (ar<1e-12).any() or not np.isfinite(Q).all() or np.max(np.linalg.norm(Q-P,axis=1))>.0100001 or np.max(abs(x))>.0060001:pen+=1
 out=[]
 for c,v in V:
  hit,_,depth=raster(c(Q),F,c.size,False);iso=hit>=0;vis=iso&(depth>v['fixed_depth']);potential=v['fixed_brow'];target=v['source_visible_brow'];pred=potential&~vis;neg=potential&~target
  classes=[np.count_nonzero(pred&target)/target.sum()]if target.any() else []
  if neg.any():classes.append(np.count_nonzero(~pred&neg)/neg.sum())
  out.append([iou(iso,v['source_patch_isolated']),iou(vis,v['source_patch_visible']),float(np.mean(classes))])
 m=np.mean(out,axis=0);shape=.55*m[0]+.45*m[1];s=(shape if arm=='A' else .65*shape+.35*m[2])-pen
 return float(s),{'shape':float(shape),'balanced_brow':float(m[2]),'views':out,'penalty':float(pen),'area_min_mm2':float(ar.min()*1e6),'max_free_shift_mm':float(np.max(np.linalg.norm(Q-P,axis=1))*1000)}
(D/'candidate-private').mkdir(exist_ok=True)
for arm in 'AB':
 start=time.monotonic();x=np.zeros(36);s,r=score(x,arm);log=[{'objective':s,'metrics':r,'coord':None}]
 for step in [.003,.001]:
  for j in range(len(x)):
   candidates=[]
   for delta in [-step,step]:
    t=x.copy();t[j]+=delta;ss,rr=score(t,arm);log.append({'objective':ss,'metrics':rr,'coord':j,'delta_mm':delta*1000});candidates.append((ss,t,rr))
   best=max(candidates,key=lambda v:v[0])
   if best[0]>s+1e-12:s,x,r=best
 assert len(log)==145
 Q=P+M@x.reshape(12,3);assert np.array_equal(Q[z['local_boundary_indices']],P[z['local_boundary_indices']])
 np.savez_compressed(D/f'candidate-private/{arm}-patch.npz',points=Q,faces=F,controls=x)
 receipt={'arm':arm,'evaluations':len(log),'wall_seconds':time.monotonic()-start,'initial':log[0],'selected':{'objective':s,'metrics':r},'full_log':log,'candidate_sha256':sha(D/f'candidate-private/{arm}-patch.npz'),'packet_sha256':sha(T/'packet.json')}
 (D/f'{arm}-fit-receipt.json').write_text(json.dumps(receipt,indent=2));print(arm,'initial',log[0]['metrics'],'selected',receipt['selected'],'secs',receipt['wall_seconds'],flush=True)
