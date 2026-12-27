"""Role adapter: reuse dense local-video calibration on the fixed explicit
Manju skin asset. Save candidate evidence and angular holdouts, not images."""
import argparse,json,sys
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('mesh',type=Path);p.add_argument('video',type=Path);p.add_argument('pose',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
repo=Path(__file__).resolve().parents[2];sys.path.insert(0,str(repo/'base'/'fitting'))
from multiview import *
cfg=json.loads((repo/'reference/manju/dense-camera-config.json').read_text());pose=json.loads(a.pose.read_text())['common_pose_fitted']
P,F=load_obj(a.mesh);E=unique_edges(F);pos=physical_pose(P,pose)
eyes=physical_pose(np.asarray(cfg['eye_centers_head']),pose)
frames=decode_local_video(a.video,cfg['image_width']//2,cfg['image_height']//2)
rows=[]
for seg in cfg['yaw_segments']:
 q=np.asarray(seg);begin,end=int(q[0,0]),int(q[-1,0])
 for i in sorted(set(range(begin,end+1,cfg['candidate_stride']))|{int(x[0]) for x in seg}):
  prior=float(np.interp(i,q[:,0],q[:,1]))
  r=calibration(frames[i],i,prior,pos,E,eyes,cfg);rows.append(r)
print('Candidates:',len(rows),'accepted:',sum(x['accepted'] for x in rows))
# Select angle coverage, not adjacent video frames. Interleaved bins are
# held out. Up to two non-adjacent samples in a bin retain temporal evidence.
bins={}
for r in rows:
 if r['accepted']:
  bin=int(((r['yaw_deg']+cfg['angle_bin_deg']/2)%360)//cfg['angle_bin_deg'])
  bins.setdefault(bin,[]).append(r)
fit=[];held=[]
for bin,items in sorted(bins.items()):
 bucket='holdout' if bin%cfg['holdout_bin_modulo']==1 else 'fit'
 items.sort(key=lambda q:q['camera_edge_mae_H']+.45*(q['eye_anchor_error_H'] or 0));chosen=[items[0]]
 for x in items[1:]:
  if len(chosen)>=cfg['max_frames_per_bin']:break
  if all(abs(x['frame']-y['frame'])>14 for y in chosen):chosen.append(x)
 for x in chosen:
  y=dict(x,angle_bin=bin,split=bucket)
  (fit if bucket=='fit' else held).append(y)
result={'common_pose':pose,'source_frames':len(frames),'config':cfg,'candidates':rows,'fit':fit,'holdout':held,
 'coverage_bins':sorted(bins),'n_candidates':len(rows),'n_accepted':sum(x['accepted'] for x in rows),'n_fit':len(fit),'n_holdout':len(held)}
(a.out/'dense-cameras.json').write_text(json.dumps(result,indent=2))
print(json.dumps({k:result[k] for k in ['source_frames','n_candidates','n_accepted','coverage_bins','n_fit','n_holdout']},indent=2))
for k in ['fit','holdout']:print(k,[(v['frame'],round(v['yaw_deg'],1),round(v['camera_edge_mae_H']*100,2)) for v in result[k]])
