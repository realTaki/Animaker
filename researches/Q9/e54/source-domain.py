"""Actual source-only right leg domain and seam qualification, no candidate."""
from pathlib import Path
import sys,json
import numpy as np
D=Path(__file__).resolve().parent;C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(C/'base/qa'))
from posed_glb import PosedGLB
m=PosedGLB(C/'dist/pilot/anime-pilot-quad.glb');s=np.load(D/'private-source-leg-domain.npz');affected=s['affected'];first=s['first'];I=s['I'];selected=s['selected'];t=m.clip_keys('Run_Loop');T=t[-1];h=1e-5
q=json.loads((D/'source-loop-qualification.json').read_text())['clips']['Run_Loop'];target=['thigh_r','calf_r','foot_r','ball_r']
def p(x):return m.parts(only=['Legs/0'],clip='Run_Loop',time=x)[0].points
a,b,c,d=[p(x)for x in [0,h,T-h,T]];dd=np.linalg.norm(((b-a)-(d-c))[affected],axis=1)*1000/h
rows=[]
for x in [0,t[1],t[-2]]:
 v=p(x)[first][I[selected]];ar=np.linalg.norm(np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]),axis=1)
 rows.append({'source_key_s':float(x),'source_selected_double_area_below_1e-12':int((ar<=1e-12).sum()),'minimum_nonzero_double_area_m2':float(ar[ar>1e-12].min())})
rec={'scope':'source-only same Run_Loop actual leg affected domain; original 4 selected complete right-chain channels, no candidate','actual_affected_raw_V':int(affected.sum()),'actual_affected_welded_V':int(affected[first].sum()),'actual_affected_T':int(selected.sum()),'actual_original_full_leg_T':len(I),'actual_original_welded_V':len(first),'actual_source_selected_velocity_jump_RMS_mm_s':float(np.sqrt(np.mean(dd**2))),'actual_source_selected_velocity_jump_p95_mm_s':float(np.quantile(dd,.95)),'actual_source_selected_velocity_jump_max_mm_s':float(dd.max()),'selected_target_channels':[z for z in q['source_channel_roster']if z['node']in target and z['path']=='rotation'],'actual_source_local_active_double_area':rows,'first_last_actual_interval_s':[float(t[1]),float(t[-1]-t[-2])]}
(D/'source-right-leg-qualification.json').write_text(json.dumps(rec,indent=2)+'\n')
print(json.dumps(rec,indent=2))
