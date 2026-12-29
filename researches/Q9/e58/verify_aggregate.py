"""Independent arithmetic on sealed private actual pair ranks and truth, no new rank or geometry labels."""
from pathlib import Path
import numpy as np,json,hashlib
D=Path(__file__).resolve().parent
q=json.loads((D/'qualification.json').read_text());s=json.loads((D/'rank-receipt.json').read_text());r=json.loads((D/'result-private.json').read_text());a=np.load(D/'private/source-input.npz');p=np.load(D/'private/rank-output.npz');v=np.load(D/'private/exact-labels.npz');F=a['F'];o=a['owner'];cnt=0

def equal(x,y):
 global cnt
 if x is None or y is None:assert x is None and y is None
 elif isinstance(x,str):assert x==y
 else:assert np.allclose(x,y,rtol=0,atol=1e-12)
 cnt+=1

def sha(x):return hashlib.sha256(Path(x).read_bytes()).hexdigest()
def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
for fil,h in [('qualification.json',r['qualification_sha256']),('rank-receipt.json',r['rank_receipt_sha256']),('rank-freeze.sha256',r['rank_freeze_sha256']),('private/source-input.npz',q['private_source_input_sha256']),('private/rank-output.npz',s['rank_npz_sha256']),('private/exact-labels.npz',r['private_exact_truth_sha256'])]:equal(sha(D/fil),h)
AA={};nn={};times={};rec={'A':[],'B':[]};
for st,bk,row in zip(q['blocks'],s['blocks'],r['blocks']):
 x,k=row['pose'],row['owner'];b=a[f'b_{x}_{k}'];y=v[f'{x}_{k}_full_truth'];nov=v[f'{x}_{k}_novel_truth'];assert np.all(~nov|y);equal(digest(b[y]),row['exact_pair_ids_sha256']);equal(digest(b[nov]),row['new_pair_ids_sha256']);equal(len(b),row['full_candidate_pairs']);equal(int(y.sum()),row['all_positive']);equal(int(nov.sum()),row['novel_positive']);m=(o[b[:,0]]==k)&(o[b[:,1]]==k);P=a['P_'+x];V=P[F];ed=np.sqrt(((np.roll(V,1,axis=1)-V)**2).sum(-1)).max(1);Q=np.maximum(ed[b[:,0]],ed[b[:,1]]);long=y&(Q>=row['longest_quartile_edge_threshold_mm']/1000-1e-15)
 truth={'all':y,'novel':nov,'internal':y&m,'external':y&~m,'inherited':y&~nov,'longest_quartile':long}
 for arm in 'AB':
  sel=p[f'{x}_{k}_{arm}'];d=p[f'{x}_{k}_{arm}_score'];idx=np.asarray(sorted(range(len(b)),key=lambda j:(d[j],*b[j])))[:4096];equal(sel,idx);equal(digest(b[sel]),bk['methods'][arm]['selected_pair_sha256']);equal(v[f'{x}_{k}_{arm}_selected_truth'],y[sel]);equal(len(sel),4096);equal(int(y[sel].sum())/len(sel),row['methods'][arm]['precision'])
  for name,z in truth.items():
   den=int(z.sum());num=int(z[sel].sum());equal(den,row[name+'_positive']);equal(num,row['methods'][arm][name+'_found']);equal(num/den if den else None,row['methods'][arm][name+'_recall']);key=(name,arm);AA[key]=AA.get(key,0)+num;nn[key]=nn.get(key,0)+den
  rec[arm].append(int(y[sel].sum())/int(y.sum()))
for arm in 'AB':
 equal(float(np.mean(rec[arm])),r['equal_block_all_recall'][arm])
 for name in truth:
  p1=r['pooled_contact_occurrences'][name][arm];equal(AA[(name,arm)],p1['found']);equal(nn[(name,arm)],p1['true']);equal(AA[(name,arm)]/nn[(name,arm)]if nn[(name,arm)]else None,p1['recall'])
for unit in ['cpu_s','wall_s']:
 t=r['timing'][unit];equal(t['common_broadphase'],sum(x['broadphase_time'][unit]for x in q['blocks']));equal(t['exhaustive_total'],t['common_broadphase']+t['exhaustive_strict_verification'])
 for arm in 'AB':
  z=t[arm];equal(z['total'],t['common_broadphase']+z['rank']+z['selected_verification']);equal(z['total_over_exhaustive'],z['total']/t['exhaustive_total'])
equal(100*(np.mean(rec['B'])-np.mean(rec['A'])),r['equal_block_all_recall_delta_pp']);equal(100*min(b-a for a,b in zip(rec['A'],rec['B'])),r['worst_block_delta_pp'])
out={'checks':cnt,'all_pass':True,'scope':'Independent aggregate and rank-selection identity arithmetic on exact frozen score/label arrays; no new score or geometry-label computation; exact native source extraction and full strict reference already completed under original lock.','result_sha256':sha(D/'result-private.json'),'rank_freeze_sha256':sha(D/'rank-freeze.sha256'),'actual_full_pairs':r['native_exact_full_count_total'],'exact_checks_each':r['exact_check_count_each_arm'],'equal_block_all_recall':r['equal_block_all_recall'],'novel':r['pooled_contact_occurrences']['novel'],'timing_cpu':r['timing']['cpu_s'],'gates':r['gates']}
(D/'independent-aggregate.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
