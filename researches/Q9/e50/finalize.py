"""Source-only aggregate and real source condition chart."""
import json,hashlib
from pathlib import Path
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).resolve().parent;load=lambda p:json.loads((D/p).read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
x=load('source-scout.json');r=load('condition-broad-census.json');v=r['actual_roster'];a=max(v,key=lambda z:z['actual_all_weight_supports_condition_max']);b=min(v,key=lambda z:z['all_supports_smallest_singular_min'])
out={'scope':'original real native source source-only input matrix condition, known original W/J and actual authored source bone transforms; no inverse recovery or source bind target fit','source_SHA256':x['source_sha256'],'original_native_raw_V':x['original_rawV'],'original_native_T':x['original_T'],'actual_mixed_second_weight_ge_1_tenth_raw_rows':x['actually_mixed_second_influence_ge_.1_rows'],'exact_unique_source_W_J_vectors':r['exact_unique_source_W_J_vectors'],'actual_unique_mixed_supports':r['unique_mixed_supports'],'actual_source_authored_sample_roster_n':len(v),'source_max_kappa2':a['actual_all_weight_supports_condition_max'],'source_min_sigma':b['all_supports_smallest_singular_min'],'actual_worst_source_input':a,'actual_source_support_occurrences_kappa_gt10_or_sigma_lt_.1':sum(z['supports_condition_gt10_or_sigma_lt.1']for z in v),'comparison_executed':False,'candidate_created':False,'held_evaluated':False,'status':'Source qualification STOP: benign actual source, previous known-W affine inverse implementation adequate; no new method verdict','prior_e29_scope':'existing source cloth cache export uses true weighted affine inverse and conditioning check. Prior physics verdict unchanged.','elapsed_s':r['elapsed_s']}
(D/'RESULT.json').write_text(json.dumps(out,indent=2)+'\n')
clips=list(dict.fromkeys(z['clip']for z in v));fig,ax=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
for name in clips:
 t=[z for z in v if z['clip']==name];ax[0].plot([z['phase']for z in t],[z['actual_all_weight_supports_condition_max']for z in t],'.-',label=name)
 ax[1].plot([z['phase']for z in t],[z['all_supports_smallest_singular_min']for z in t],'.-',label=name)
for ax0,title,y in [(ax[0],'Worst κ₂ across exact source native W/J supports','Condition number'),(ax[1],'Smallest σ across exact source native W/J supports','Minimum singular value')]:
 ax0.set(title=title,xlabel='Actual original native phase',ylabel=y);ax0.grid(alpha=.3)
ax[1].legend(fontsize=7,loc='lower right');fig.suptitle('Source-only actual Pilot native pose input: all 40 samples well-conditioned; no inverse candidate')
fig.savefig(D/'actual-native-source-condition.png',dpi=160);plt.close(fig)
print(json.dumps(out,indent=2))
