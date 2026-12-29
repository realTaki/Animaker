"""All adjacent original actual source motion key midpoints, source matrix qualification only."""
import json,numpy as np
from mapped_motion import Source,D,CLIPS
s=Source();need=sorted(set(int(j)for n,i,p,J,W in s.actual_owners()for j in J[(W>0).sum(1)>4][W[(W>0).sum(1)>4]>0]))
out={}
for c in CLIPS:
 ts=s.s.clip_keys(c);t=(ts[:-1]+ts[1:])*.5;V=[]
 for z in t:
  M=s.mat(c,float(z));V.append(float(max(abs(M[j]-M[s.groups[j]]).max()for j in need)))
 out[c]={'actual_all_adjacent_key_midpoints':len(t),'max_matrix_abs_difference':max(V),'all_within_1e_6':max(V)<=1e-6}
r={'actual_full_positive_support_joint_count':len(need),'actual_source_subframe_checks':sum(x['actual_all_adjacent_key_midpoints']for x in out.values()),'actual_clip_subframe_results':out,'max_matrix_abs_difference':max(x['max_matrix_abs_difference']for x in out.values()),'scope':'Source-known anatomical mapped transforms only, no target posed geometry or B. Every actual adjacent source key midpoint; no continuous equivalence proof for animated helpers.'}
(D/'actual-mapped-midpoint-qualification.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
