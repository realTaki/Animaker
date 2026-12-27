"""Fit a bounded symmetric side-cheek/pinna displacement on actual head.
Use only fit-view residuals to choose the amplitude; report held-out views
without optimization. No source image enters the runtime model.
"""
import argparse,json,sys,numpy as np
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('actual_head',type=Path);p.add_argument('video',type=Path);p.add_argument('calibration',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'base/fitting'))
from multiview import decode_local_video,unique_edges,physical_pose,project,extract_skin_edges,edge_extent
C=json.loads(a.calibration.read_text());cfg=C['config'];pose=C['common_pose'];H=json.loads(a.actual_head.read_text());V=np.array(H['vertices']);F=H['faces'];E=unique_edges(F);frames=decode_local_video(a.video,360,640)
O=[]
for q in C['fit']+C['holdout']:
 yaw=(q['yaw_deg']+180)%360-180
 if abs(yaw)>76:continue
 o=extract_skin_edges(frames[q['frame']],range(490,555,5),cfg)
 if len(o)<10:continue
 O.append((q,o))
def smooth(x):x=np.clip(x,0,1);return x*x*(3-2*x)
x,y,z=V.T
w=smooth((y-.12)/.09)*smooth((.42-y)/.11)*smooth((z+.14)/.09)*smooth((.21-z)/.13)*smooth((abs(x)-.20)/.13)*(1-smooth((z-.06)/.10)*smooth((y-.24)/.08))
runs=[]
for amp in [0,.008,.012,.016,.020,.024,.028,.032,.036,.040]:
 d=amp*w;d*=smooth((d-.0005)/.00075) # zero region protects all audited actual eyelid labels at selected amplitude
 W=V.copy();W[:,0]-=np.sign(x)*d;P=physical_pose(W,pose);r=[]
 for q,o in O:
  err=edge_extent(project(P,q['yaw_deg'],q['offset']),E,o[:,0])-o[:,1:]
  r.append(dict(frame=q['frame'],split=q['split'],yaw=float((q['yaw_deg']+180)%360-180),mean_H=float(np.mean(abs(err))),width_error_H=float(np.mean(abs(err[:,1]-err[:,0])))))
 stats={}
 for split in ['fit','holdout']:
  rr=[q for q in r if q['split']==split];assert len(rr)>=4
  stats[split]=dict(n=len(rr),mean_H=float(np.mean([q['mean_H'] for q in rr])),width_H=float(np.mean([q['width_error_H'] for q in rr])))
 runs.append(dict(amplitude=amp,summary=stats,frames=r,max_shift=float(np.max(abs(W[:,0]-x)))));print(amp,stats,flush=True)
selected=min(runs,key=lambda r:r['summary']['fit']['mean_H'])
a.out.write_text(json.dumps({'scope':'Actual semantic neutral head, valid source rows490..550, abs yaw≤76, frozen cameras and common pose; symmetric anatomical side-cheek/pinna field, fitted amplitude selected on fit only; held-out is diagnostic','selected':selected['amplitude'],'runs':runs},indent=2))
print('fit-only selected',selected['amplitude'])
