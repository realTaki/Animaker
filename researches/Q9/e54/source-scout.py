"""Actual source-only loop endpoint/one-sided velocity qualification. No candidate."""
from pathlib import Path
import sys,json,hashlib,time
from collections import Counter
import numpy as np
from scipy.spatial.transform import Rotation
C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');D=Path(__file__).resolve().parent
sys.path.insert(0,str(C/'base/qa'))
from posed_glb import PosedGLB
P=C/'dist/pilot/anime-pilot-quad.glb';sha=hashlib.sha256(P.read_bytes()).hexdigest();assert sha=='debe36af559354a29572f48dccbe0bfddf70018e7152dc8594b22494dd884ede';m=PosedGLB(P);sur=list(m.surfaces())
clips=['Stroll_Loop','Walk_Loop','Trot_Loop','Jog_Loop','Run_Loop','Sprint_Loop']
out={'scope':'Actual prior native Pilot R212 creator/authored animation clips, seam C0 + physical one-sided source derivative; not candidate, no held samples, no ideal motion reference.','source_SHA256':sha,'source_actual_owner_count':len(sur),'clips':{}}
tic=time.monotonic()
for clip in clips:
 a=m.clip(clip);dur=m.clip_length(clip);channels=[]
 for ch in a['channels']:
  s=a['samplers'][ch['sampler']];k=ch['target']['node'];path=ch['target']['path'];name=m.nodes[k]['name'];t=m.array(s['input']).ravel();v=m.array(s['output'])
  if path not in ('rotation','translation')or s.get('interpolation','LINEAR')!='LINEAR' or len(t)<3 or len(v)!=len(t):raise RuntimeError('unexpected actual channel')
  if path=='rotation':
   Q=Rotation.from_quat(v);v1=(Q[1]*Q[0].inv()).as_rotvec()/(t[1]-t[0]);v2=(Q[-1]*Q[-2].inv()).as_rotvec()/(t[-1]-t[-2]);jump=(Q[0]*Q[-1].inv()).magnitude()*180/np.pi;fac=180/np.pi
  else:
   v1=(v[1]-v[0])/(t[1]-t[0]);v2=(v[-1]-v[-2])/(t[-1]-t[-2]);jump=np.linalg.norm(v[-1]-v[0])*1000;fac=1000
  channels.append({'channel':ch['sampler'],'node':name,'node_id':int(k),'path':path,'first_last_key_same_value_bits':bool(np.array_equal(v[0].astype('<f4').view('u4'),v[-1].astype('<f4').view('u4'))),'key_count':len(t),'duration':float(t[-1]),'min_interval_s':float(np.diff(t).min()),'first_interval_s':float(t[1]-t[0]),'last_interval_s':float(t[-1]-t[-2]),'actual_source_endpoint_position_or_angle_difference':float(jump),'actual_source_incoming_speed':float(np.linalg.norm(v2)*fac),'actual_source_outgoing_speed':float(np.linalg.norm(v1)*fac),'actual_source_velocity_jump':float(np.linalg.norm(v1-v2)*fac),'units':'deg/s and degrees'if path=='rotation'else'mm/s and mm'})
 dt=1e-5
 pts=[{p.name:p.points for p in m.parts(clip=clip,time=t)}for t in [0,dt,dur-dt,dur]]
 d=[];vd={};l=0
 for n in pts[0]:
  D0=pts[0][n];D1=pts[1][n];D2=pts[2][n];D3=pts[3][n];j=np.linalg.norm((D1-D0)/dt-(D3-D2)/dt,axis=1)*1000
  ep=np.linalg.norm(D0-D3,axis=1)*1000;d.append(j)
  vd[n]={'raw_vertices':len(j),'seam_position_max_mm':float(ep.max()),'actual_seam_velocity_jump_RMS_mm_s':float(np.sqrt(np.mean(j*j))),'p95_mm_s':float(np.quantile(j,.95)),'max_mm_s':float(j.max())}
  l+=len(j)
 j=np.concatenate(d);out['clips'][clip]={'duration_s':dur,'source_channel_roster':channels,'all_actual_native_raw_rows':l,'endpoint_world_max_mm':max(z['seam_position_max_mm']for z in vd.values()),'actual_full_world_seam_velocity_jump_RMS_mm_s':float(np.sqrt(np.mean(j*j))),'p95_mm_s':float(np.quantile(j,.95)),'max_mm_s':float(j.max()),'source_parts':vd,'one_sided_difference_window_s':dt}
 print(clip,'raw',l,'max C0',out['clips'][clip]['endpoint_world_max_mm'],'full world RMS/p95/max',*[round(out['clips'][clip][k],2)for k in ['actual_full_world_seam_velocity_jump_RMS_mm_s','p95_mm_s','max_mm_s']],flush=True)
out['elapsed_s']=time.monotonic()-tic;(D/'source-loop-qualification.json').write_text(json.dumps(out,indent=2)+'\n')
