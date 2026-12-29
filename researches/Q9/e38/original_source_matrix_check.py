"""Check all exact original native source diagnostic clips and midpoints also retain helper equality."""
import json,numpy as np
from mapped_motion import Source,D
s=Source();need=sorted(set(int(j)for n,i,p,J,W in s.actual_owners()for j in J[(W>0).sum(1)>4][W[(W>0).sum(1)>4]>0]))
out={}
for c in [x['name']for x in s.g.doc.get('animations',[])]:
 ts=s.g.clip_keys(c);tm=(ts[:-1]+ts[1:])*.5;mx=0.;maxlocal=0.;known=set(s.joints[k]for k in need if s.groups[k]!=k)
 for t in np.r_[ts,tm]:
  mo=s.g._at_time(c,float(t));assert not any(i in known for i,k in mo),'original helper has authored independent channels'
  W=s.g.world(moved=mo);M=np.array([W[j]for j in s.joints])@s.ib;mx=max(mx,float(max(abs(M[j]-M[s.groups[j]]).max()for j in need)))
 out[c]={'actual_original_native_key_count':len(ts),'actual_original_native_adjacent_midpoints':len(tm),'max_matrix_abs_diff':mx,'no_source_helper_independent_animation':True}
r={'original_native_source_diagnostic_clips':out,'all_matrix_difference_le_1e_6':all(x['max_matrix_abs_diff']<=1e-6 for x in out.values()),'scope':'Existing source native controlled diagnostic clips, not original external creator body motion.'};(D/'original-source-matrix-qualification.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
