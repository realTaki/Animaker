"""Source-only real observed low-band exit and swing maxima; no candidate or held starts."""
from pathlib import Path
import numpy as np,json,time,hashlib
D=Path(__file__).resolve().parent;z=np.load(D/'private-source-dev-soles-corrected.npz');c=json.loads((D/'source-cycle-dev-corrected.json').read_text())['rows'];clips=['Walk_Loop','Run_Loop'];phase=z['phases'];assert np.array_equal(phase,np.arange(64)/64)
floor=float(np.median([np.quantile(z[k][:,j,:,1]*1000,.05,axis=1).min()for k in clips for j in range(2)]))
def events(y,th):
 v=y<=th;ev=[]
 for i in np.flatnonzero(v!=np.roll(v,1)):
  lo=(i-1)%len(y);u=(th-y[lo])/(y[i]-y[lo]);f=((lo+u)/len(y))%1
  ev.append({'phase':float(f),'type':'on'if v[i]else'off'})
 return ev,int(v.sum())
def xyz_stats(v):
 return {'median':np.median(v,axis=0).tolist(),'p10':np.quantile(v,.1,axis=0).tolist(),'p90':np.quantile(v,.9,axis=0).tolist()}
rec={'scope':'Actual source-dev fixed low-band p05 support EXIT + observed max swing height anchors. Source threshold-sensitive onset explicitly abstained; floor proxy from source lower-envelope minima, not physical ground truth. Virtual conveyor source estimated from persistent actual material contact vertex XZ velocities (source in-place). No held/candidate.','source_floor_proxy_mm':floor,'primary_low_band_offset_mm':5.,'source_sensitivity_offsets_mm':[3.,5.,7.],'actual_source_clips':{},'phase_map':{}}
for k in clips:
 x=z[k]*1000;T=c[k]['native_duration_s'];dt=T/64;row={'actual_native_duration_s':T,'foot':{}};vpool=[]
 for j,s in enumerate('lr'):
  yy=x[:,j,:,1];y=np.quantile(yy,.05,axis=1);obs={}
  for d in [3,5,7]:
   ev,occup=events(y,floor+d);assert len(ev)==2 and {u['type']for u in ev}=={'on','off'}
   obs[str(d)]={'event_roster':ev,'actual_dev_pose_count_low_band':occup}
  offs=[next(x['phase']for x in obs[str(k)]['event_roster']if x['type']=='off')for k in [3,5,7]];ons=[next(x['phase']for x in obs[str(k)]['event_roster']if x['type']=='on')for k in [3,5,7]]
  cd=lambda a,b:abs((a-b+.5)%1-.5)
  assert max(cd(a,b)for a in offs for b in offs)<=.025
  peakidx=int(np.argmax(y));active=(yy<=floor+5)&(np.roll(yy,1,axis=0)<=floor+5)&(np.roll(yy,-1,axis=0)<=floor+5)
  vel=(np.roll(x[:,j],-1,axis=0)-np.roll(x[:,j],1,axis=0))/(2*dt);vp=vel[active][:,[0,2]];vpool.append(vp);assert len(vp)>100
  row['foot'][s]={'low_band_threshold_sensitivity':obs,'actual_exit_max_cyclic_phase_span':max(cd(a,b)for a in offs for b in offs),'actual_onset_max_cyclic_phase_span_reporting_only':max(cd(a,b)for a in ons for b in ons),'primary_exit_phase':offs[1],'source_swing_p05_max_phase':float(phase[peakidx]),'source_swing_p05_max_height_mm':float(y[peakidx]),'source_actual_persistent_low_material_vertex_velocity_samples':len(vp),'source_XZ_velocity_mm_s':xyz_stats(vp)}
 v=np.vstack(vpool);med=np.median(v,axis=0);err=np.linalg.norm(v-med,axis=1);row['source_virtual_conveyor_XZ_mm_s']=med.tolist();row['actual_dev_persistent_low_vertex_samples']=len(v);row['source_dev_conveyor_residual_RMS_mm_s']=float(np.sqrt(np.mean(err*err)));rec['actual_source_clips'][k]=row
def anchors(k):
 z=rec['actual_source_clips'][k]['foot'];base=z['r']['primary_exit_phase'];a=[base]
 for v in [z['r']['source_swing_p05_max_phase'],z['l']['primary_exit_phase'],z['l']['source_swing_p05_max_phase']]:
  if v<=a[-1]:v+=1
  assert v>a[-1]and v<base+1;a.append(v)
 a.append(base+1);return a
W,R=map(anchors,clips);rec['phase_map']={'scope':'Continuous periodic piecewise-linear chart through two stable low-band EXIT and two actual source swing p05 maxima; used only to select initial destination phase, not warp either actual source rate during blend.','anchor_labels':['right_exit','right_swing_max','left_exit','left_swing_max','right_exit_next_period'],'walk_unwrapped_phases':W,'run_unwrapped_phases':R,'map_slopes':(np.diff(R)/np.diff(W)).tolist()}
(D/'source-phase-map-corrected.json').write_text(json.dumps(rec,indent=2)+'\n')
print(json.dumps(rec['phase_map'],indent=2));print('shared floor',floor);print('conveyor',[rec['actual_source_clips'][k]['source_virtual_conveyor_XZ_mm_s']for k in clips])
