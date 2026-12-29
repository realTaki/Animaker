"""Read-only persisted actual contact witness attribution."""
import json,hashlib
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent;E=D/'evaluation';r=json.load(open(E/'result.json'));o={}
for n in 'AB':
 a=np.load(D/(n+'-geometry.npz'));p=np.load(E/(n+'-rest-physical.npz'));pairs=p['context_pairs'];u=np.unique(pairs[:,0]);f=p['F'][u];v=p['P'][f,1];base=set(map(tuple,pairs.tolist()))
 o[n]={'rest_pair_count':len(pairs),'rest_affected_candidate_facets':len(u),'candidate_facets_touch_lower_cuff':int(np.isin(f,a['cuff0']).any(1).sum()),'candidate_facets_touch_upper_cuff':int(np.isin(f,a['cuff1']).any(1).sum()),'rest_candidate_witness_local_y_mm_range':[float(v.min()*1000),float(v.max()*1000)],'same_rest_pair_ids_at_each_native_pose':{},'actual_rest_witness_sha':hashlib.sha256((E/(n+'-rest-physical.npz')).read_bytes()).hexdigest()}
 for s in ['bend_half','bend_full','side_half','side_full']:
  q=np.load(E/(n+'-'+s+'-physical.npz'))['context_pairs'];o[n]['same_rest_pair_ids_at_each_native_pose'][s]=len(set(map(tuple,q.tolist()))&base)
(D/'contact-summary.json').write_text(json.dumps({'scope':'Posthoc actual persisted witness localization. Exact native candidate and fixed context face pair IDs persist across poses, different A/B topology and original source, no claim of matching source identities. All source true ROI/context proper counts 0. Cuffs exact but zipper adjacent strip can penetrate contextual geometry.',**o},indent=2)+'\n')
