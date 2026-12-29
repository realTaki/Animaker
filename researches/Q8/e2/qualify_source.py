"""Actual 28 pure native source subframes only. DO NOT fit any candidate here."""
import ctypes as ct,json,time,hashlib
from pathlib import Path
import numpy as np
from final_features import Native,Mouth,actual_features,CONTROLS,PURE,YAW,native_profile,array_sha,SOURCE_SHA
from inverse_solver import Cache,StaticRaster
D=Path(__file__).resolve().parent
R=D.parent/'q8e1'
H=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
J=lambda p:json.loads(Path(p).read_text())
def write(p,x):
 with Path(p).open('x')as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')
def key(c):return tuple(np.rint(np.asarray(c,float)*1e7).astype(np.int64).tolist())
def featkey(f):return np.ascontiguousarray(f,dtype=np.float64).tobytes()
start=time.monotonic()
assert H(D/'source.glb')==SOURCE_SHA=='3a81d9959714a92691ab2fdb69aae35304d35587ec9a7019f0e108cb8414d751'
assert H(R/'optimized-continuation/OPTIMIZED-STOP-HANDOFF.sha256')=='8570ea9b492bee60554606845d8605f6e839436ad47cc845e7f7debb758ec893'
assert H(D/'indexed_owner_raster.so')=='c7bb4e102dd371211e65279141b42d12201e2a6a78751809414e0f5cc44c7779'
receipt=J(D/'inverse-input/cache-receipt.json');p=J(D/'inverse-input/pure-data.json');old=J(D/'pure-source-observations.json')['rows']
assert H(D/'inverse-input/pure-data.json')==receipt['pure_data_sha256']and H(D/'inverse-input/native-decoder-73.npz')==receipt['decoder_cache_sha256']
assert len(p['rows'])==len(old)==41 and all(a['pure_clip']==b['clip']and a['author_coeff']==b['source_coeff']for a,b in zip(p['rows'],old))
assert len(p['feature_scale'])==73
oldkeys={key(a['author_coeff'])for a in p['rows']};oldtime={(a['clip'],float(a['time_s']))for a in old if a['time_s']is not None}
assert len(oldkeys)==41
# Instantiate only the exact forward method, not Cache.__init__/direct/fit_ridge,
# and not any alternate solver. Old row maps serve identity/collision checks only.
with np.load(D/'inverse-input/native-decoder-73.npz',allow_pickle=False)as z:
 d={k:np.ascontiguousarray(z[k])if z[k].ndim else z[k]for k in z.files}
cache=Cache.__new__(Cache);cache.d=d;cache.static_forward=StaticRaster(d)
cache.scale=np.asarray(p['feature_scale'],float)
cache.neutral=np.asarray(next(a['feature']for a in p['rows']if a['pure_clip']=='neutral'),float)
n=Native();mouth=Mouth(n)
assert len(n.part_names)==215 and len(n.P)==183038 and len(n.F)==326632 and int(n.changed.sum())==9524
fractions=(.137,.263,.379,.547,.683,.827,.943)
roster=[];interval_receipts=[]
for i,cl in enumerate(PURE):
 t=n.schem['clips'][cl]['pure_development_only_native_key_times'];w=[native_profile(n.m,cl,x)for x in t]
 eligible=[j for j in range(len(t)-1)if w[j][i]==0 and w[j+1][i]==1 and all(w[j][k]==0 and w[j+1][k]==0 for k in range(4)if k!=i)]
 assert eligible,'No actual author zero-to-one pure interval'
 j=eligible[0];lo=float(t[j]);hi=float(t[j+1]);assert hi>lo
 interval_receipts.append({'clip':cl,'native_key_interval_index':j,'native_earliest_qualifying_interval_s':[lo,hi],'native_source_endpoint_coeff':[w[j].tolist(),w[j+1].tolist()]})
 for f in fractions:roster.append((i,cl,f,lo+f*(hi-lo)))
perm=np.random.default_rng(20261230).permutation(28).tolist()
write(D/'SOURCE-ROSTER.json',{'scope':'Fixed actual oldest qualifying native pure interval and opaque permutation, before new source measurements. No candidate or held mixture.','actual_original_source_sha256':SOURCE_SHA,'actual_intervals':interval_receipts,'fixed_fractions':list(fractions),'permutation':perm,'roster_count':len(roster)})
truth=[];blind=[];old_features={};new_features={};collisions=[];seenkeys=set();seentimes=set();group_seen=np.zeros(12,bool)
for ij,a in enumerate(p['rows']):
 old_features.setdefault(featkey(a['feature']),[]).append((ij,key(a['author_coeff'])))
with (D/'source-observation-rows.jsonl').open('x',buffering=1)as log:
 for ix,j in enumerate(perm):
  i,cl,fr,t=roster[j];uid=f'e2-case-{ix:02d}'
  co=native_profile(n.m,cl,t);P,F=n.read_actual(cl,t);err=float(np.abs(P-n.points(co)).max())
  ckey=key(co);ct=(cl,float(t))
  unique=ct not in oldtime and ct not in seentimes and ckey not in oldkeys and ckey not in seenkeys
  pure=bool(np.isfinite(co).all()and np.all((co>=0)&(co<=1))and np.count_nonzero(co)==1 and 0<co[i]<1)
  source_feature,rs,fs=actual_features(n,mouth,P)
  cfeature=cache.measure(co) if pure else None
  valid=bool(source_feature is not None and cfeature is not None and source_feature.shape==(73,)and cfeature.shape==(73,)and np.isfinite(source_feature).all()and np.isfinite(cfeature).all())
  fmax=float(np.max(np.abs(source_feature-cfeature)))if valid else None
  true_loss=float(np.mean((cache.normalized(cfeature)-cache.normalized(source_feature))**2))if valid else None
  row={'id':uid,'clip':cl,'source_original_control_index':i,'actual_native_interval_fraction':fr,'actual_time_s':t,'actual_author_coeff':co.tolist(),'actual_original_full_P_sha256':array_sha(P),'actual_original_I_exact':bool(np.array_equal(F,n.F)),'actual_full_P_cache_max_m':err,'unique_new_clip_time_and_control':bool(unique),'actual_pure_in_domain':pure,'actual_feature_support':valid,'actual_true_cache_feature_max_abs':fmax,'actual_true_vector_loss':true_loss,'actual_source_mask_render_s':rs,'actual_source_feature_s':fs}
  truth.append(row);blind.append({'id':uid,'feature':source_feature.tolist()if source_feature is not None else None})
  seenkeys.add(ckey);seentimes.add(ct)
  if valid:
   # Count/moment first 72 features, two views; true observed count of
   # each semantic group may be zero in one view. Retain all such rows.
   group_seen|=np.any(source_feature[:72].reshape(2,12,3)[:,:,0]>0,axis=0)
   fk=featkey(source_feature)
   for oldix,k in old_features.get(fk,[]):
    if k!=ckey:collisions.append({'kind':'new_vs_old','new_id':uid,'old_row':oldix,'new_control_key':list(ckey),'old_control_key':list(k)})
   for other,k in new_features.get(fk,[]):
    if k!=ckey:collisions.append({'kind':'new_vs_new','new_id':uid,'other_new_id':other,'new_control_key':list(ckey),'other_control_key':list(k)})
   new_features.setdefault(fk,[]).append((uid,ckey))
  log.write(json.dumps({'truth':row,'feature':blind[-1]['feature']},allow_nan=False)+'\n');log.flush()
  print(uid,'source only',cl,fr,'supported',valid,'cache feature max',fmax,'co',co.tolist(),flush=True)
# All rows preserved even if qualification fails; no dropping or re-selection.
assert len(truth)==len(blind)==28
write(D/'private-source-truth.json',{'scope':'Actual pure native source control/time/P hash and true-vector loss for independent evaluator only. Never read by solver.','source_sha256':SOURCE_SHA,'roster_sha256':H(D/'SOURCE-ROSTER.json'),'cases':truth,'actual_distinct_control_exact_feature_collisions':collisions})
write(D/'blind-observations.json',{'scope':'Opaque independently permuted case IDs and actual same 73 source feature vector only. No control labels, source time, clip or true loss.','cases':blind})
gates={'exact_28_new_author_states':len(seenkeys)==len(seentimes)==28 and all(r['unique_new_clip_time_and_control']and r['actual_pure_in_domain']for r in truth),'exact_native_shape_identity_and_cache':all(r['actual_original_I_exact']and r['actual_full_P_cache_max_m']<=1e-9 for r in truth),'all_new_actual_73_source_features_available_and_cache_parity':all(r['actual_feature_support']and r['actual_true_cache_feature_max_abs']<=1e-12 for r in truth),'all_12_original_semantic_groups_seen':bool(group_seen.all()),'actual_source_unchanged':H(D/'source.glb')==SOURCE_SHA}
out={'scope':'Source-only exact 28 new subframe qualification within same four original authored clip paths, not independent character/artist/shape. No A/M fit, B, held mixtures, stock or source edit.', 'source_sha256':SOURCE_SHA,'source_roster_sha256':H(D/'SOURCE-ROSTER.json'),'private_truth_sha256':H(D/'private-source-truth.json'),'blind_observations_sha256':H(D/'blind-observations.json'),'source_row_receipt_sha256':H(D/'source-observation-rows.jsonl'),'actual_source_rows':len(truth),'actual_semantic_group_seen':group_seen.tolist(),'exact_feature_collision_count':len(collisions),'exact_new_vs_new_collisions':sum(r['kind']=='new_vs_new'for r in collisions),'exact_new_vs_old_collisions':sum(r['kind']=='new_vs_old'for r in collisions),'all_source_true_vector_losses':[{ 'id':r['id'],'loss':r['actual_true_vector_loss']}for r in truth],'actual_true_zero_losses':sum(r['actual_true_vector_loss']==0 for r in truth),'actual_source_max_P_cache_m':max(r['actual_full_P_cache_max_m']for r in truth),'actual_source_max_feature_abs':max((r['actual_true_cache_feature_max_abs']for r in truth if r['actual_true_cache_feature_max_abs']is not None),default=None),'gates':gates,'qualified':all(gates.values()),'wall_s':time.monotonic()-start,'no_A_M_or_B_or_held_mixture':True}
write(D/'source-qualification.json',out)
if out['qualified']:
 write(D/'blind-admission.json',{'scope':'Source qualification permission for blind 28-vector solver only, no true label/time/source loss.','source_qualification_sha256':H(D/'source-qualification.json'),'blind_observations_sha256':H(D/'blind-observations.json'),'source_row_count':28,'source_qualified':True})
print(json.dumps(out,indent=2),flush=True)
