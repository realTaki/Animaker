"""Produce a source-native fixed decoder cache and pure-only feature inputs.
Executed only after final prefit release; never loads a held clip."""
from final_features import *
n=Native();m=Mouth(n)
o=js(D/'pure-source-observations.json');k=js(D/'mouth-curve-source-observations.json');qual=js(D/'mouth-curve-qualification.json')
assert qual['qualified']and H(D/'mouth-curve-source-observations.json')==qual['extra_mouth_observation_sha256']
assert H(D/'pure-source-observations.json')==qual['original_72_measurement_sha256']
assert len(o['rows'])==len(k['rows'])==41
r=[]
for a,b in zip(o['rows'],k['rows']):
 assert a['clip']==b['clip']and a['time_s']==b['time_s']and a['source_coeff']==b['source_coeff']and a['actual_full_position_SHA']==b['exact_original_full_position_SHA']and b['qualified']
 r.append({'split':a['split'],'pure_clip':a['clip'],'author_coeff':a['source_coeff'],'feature':a['feature']+[b['mouth_curve_observation']]})
scale=np.r_[o['scale'],qual['new_feature_scale']]
assert len(scale)==73
C=D/'inverse-input';C.mkdir(exist_ok=False)
write(C/'pure-data.json',{'scope':'Pure actual author source observation only; no held clip/label/data.', 'source_sha256':SOURCE_SHA,'names':list(CONTROLS),'feature_scale':scale.tolist(),'rows':r})
data={'Bactive':n.B[:,n.changed],'head_area':np.asarray([n.neutral_area[y]for y in YAW[:2]])}
for i,y in enumerate(YAW[:2]):
 v=n.views[y]
 data.update({f'{i}Q':v['Q'],f'{i}B':v['B'],f'{i}F':v['F'],f'{i}G':v['group']})
data.update({'2Q':m.Q,'2B':m.B,'2F':m.F,'2G':m.group,'mouth_Q':m.Qm,'mouth_B':m.Bm,'mouth_c':m.centres,'mouth_half':np.array(m.half),'mouth_width':np.array(m.width)})
np.savez(C/'native-decoder-73.npz',**data)
write(C/'cache-receipt.json',{'source_sha256':SOURCE_SHA,'pure_data_sha256':H(C/'pure-data.json'),'decoder_cache_sha256':H(C/'native-decoder-73.npz'),'scope':'Actual pure native source peaks and original source projections; only fixed known decoder geometry, no source clip file or held target values, original source remains immutable.'})
print('pure decoder/input frozen',H(C/'cache-receipt.json'),flush=True)
