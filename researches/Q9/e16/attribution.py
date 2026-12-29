"""Posthoc actual face-lineage accounting, no additional fitting or held scoring."""
import numpy as np,json
from pathlib import Path
m=np.load('masks-private.npz');A=np.load('PC-source-private.npz');orig=A['F'];roi=m['roi'];band=m['band']&roi
rr={}
for n in ['A','B']:
 z=np.load(n+'-selection.npz');ids=z['source_face_ids'];F=z['F'];exact=np.zeros(len(orig),bool);exact[ids]=np.all(F==orig[ids],axis=1)
 row={k:{'source_T':int(mask.sum()),'retained_exact_directed_T':int((mask&exact).sum()),'retained_but_changed_T':int(np.sum(mask[ids]&~exact[ids])),'removed_T':int(mask.sum()-mask[ids].sum())}for k,mask in [('joint_band',band),('other_local',roi&~band)]}
 row['new_pairs_by_state']={}
 for s in ['0','30','60','90','110']:
  p=np.load('evaluation/'+s+'-pairs-private.npz')[n+'_new'];row['new_pairs_by_state'][s]={'total':len(p),'at_least_one_changed_directed_face':int((~exact[p]).any(1).sum()),'touch_actual_joint_band':int(band[p].any(1).sum())}
 rr[n]=row
Path('attribution.json').write_text(json.dumps({'scope':'Posthoc structural attribution, not a new gate. Actual source-directed faces retained/remapped and actual new source face-based proper pairs. Same source face ID can have adopted endpoint, so this is lineage-based not bit-identical geometry witness identity.',**rr},indent=2)+'\n')
