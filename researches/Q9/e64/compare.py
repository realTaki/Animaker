"""Unmodified canonical parity and fixed warm/ABBA/BAAB measurements on actual source geometry."""
from pathlib import Path
import os,sys,platform,resource,time,json,hashlib,numpy as np,scipy
import strict_crossing_gate as canon
from broadphase import timed_a,timed_b,strict,stamp,elapsed
D=Path(__file__).resolve().parent
ENV=['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'];assert all(os.environ.get(k)=='1'for k in ENV)
CANON='21ffac1bfb38eb94ba8c066911c193da1b5b05a8484c00a01f5659f9583031e8'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dig(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def dump(p,d):Path(p).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def threads():return int(next(x.split(':')[1]for x in Path('/proc/self/status').read_text().splitlines()if x.startswith('Threads:')))
def pack(a,b):return {'candidate_pairs':len(a),'strict_pairs':len(b),'candidate_bytes':a.nbytes,'strict_bytes':b.nbytes,'candidate_sha256':dig(a),'strict_sha256':dig(b)}
def one(P,F,ch,a):
 before=threads();c,r=(timed_a if a=='A'else timed_b)(P,F,ch);d,s=strict(P,F,c);after=threads();r.update(pack(c,d));r['full_strict_check']=s;r['total_from_three_stages']={u:sum(r[k][u]for k in ['setup','query_filter_sort','full_strict_check'])for u in ['cpu_s','wall_s']};r['process_threads_before_after']=[before,after];assert before==after==1;return r,c,d

def ids(p):return (p[:,0].astype(np.int64)<<32)|p[:,1].astype(np.int64)
def main():
 start=time.monotonic();assert not(D/'result-private.json').exists();assert sha(canon.__file__)==CANON and threads()==1
 q=json.loads((D/'qualification.json').read_text());assert q['qualified'] and not q['alternative_broadphase_generated'] and not q['new_pose_candidate_pairs_read'] and not q['strict_labels_read'];inputs={}
 for r in q['blocks']:
  p=D/'private/input'/f'{r["block"]}.npz';assert sha(p)==r['private_input_sha256'];z=np.load(p);P,F,ch=[z[k]for k in ('P','F','ch')];assert dig(P)==r['actual_pose_geometry_sha256'] and dig(F)==r['source_stable_face_indices_sha256'] and dig(ch)==r['source_original_ROI_sha256'];inputs[r['block']]=(P,F,ch)
 high0=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
 # One actual G0 warm-up A then B; no timing included in comparative totals.
 P,F,ch=inputs['G0'];wa,ca,sa=one(P,F,ch,'A');wb,cb,sb=one(P,F,ch,'B');assert np.array_equal(ca,cb) and np.array_equal(sa,sb);warm={'source':'G0','excluded_from_comparative_timing':True,'A':wa,'B':wb};warm_pair=(ca,sa);print('warm parity',pack(ca,sa),flush=True)
 refs={};results=[];private={};
 for block,order in [('W0','ABBA'),('W073','BAAB'),('W217','ABBA'),('G0','BAAB')]:
  P,F,ch=inputs[block];reps={a:[]for a in 'AB'};baseline=None
  for arm in order:
   r,cc,ss=one(P,F,ch,arm);reps[arm].append(r)
   if baseline is None:baseline=(cc,ss)
   else:assert np.array_equal(cc,baseline[0]) and np.array_equal(ss,baseline[1]);assert cc.dtype==baseline[0].dtype and ss.dtype==baseline[1].dtype
   print(block,arm,'rep',len(reps[arm]),r,flush=True)
  assert all(len(reps[a])==2 for a in 'AB');cc,ss=baseline
  # Independently exact unmodified canonical function on same original native data AFTER timed repeats.
  ct=stamp();ref=canon.candidates(P,F,ch);canonical_time=elapsed(ct);t=P[F];x=canon.penetrating(t[ref[:,0]],t[ref[:,1]])|canon.penetrating(t[ref[:,1]],t[ref[:,0]]);sref=ref[x];assert np.array_equal(ref,cc) and np.array_equal(sref,ss) and ref.dtype==cc.dtype and sref.dtype==ss.dtype
  if block=='G0':assert np.array_equal(cc,warm_pair[0]) and np.array_equal(ss,warm_pair[1])
  refs[block]=ss;private[f'{block}_canonical_candidates']=ref;private[f'{block}_canonical_strict']=sref
  med={a:{**{k:{u:float(np.median([r[k][u]for r in reps[a]]))for u in ['cpu_s','wall_s']}for k in ['setup','query_filter_sort','full_strict_check','total_from_three_stages']},'raw_query_neighbor_occurrences':int(np.median([r['raw_query_neighbor_occurrences']for r in reps[a]])),'max_raw_neighbors_single_selected_face':int(np.median([r['max_raw_neighbors_single_selected_face']for r in reps[a]]))}for a in 'AB'}
  for a in 'AB':assert reps[a][0]['raw_query_neighbor_occurrences']==reps[a][1]['raw_query_neighbor_occurrences']
  row={'block':block,'source':'Willow'if block.startswith('W')else'GirlA','timed_order':order,'exact_reference':pack(ref,sref),'untimed_canonical_broadphase_audit_time':canonical_time,'timed_repetitions':reps,'per_method_medians':med,'exact_A_B_all_repeats_canonical_parity':True};results.append(row);print('verified canonical',block,row['exact_reference'],flush=True)
 # Actual native original labels at distinct source states, source-relative new pairs by stable IDs.
 rest=ids(refs['W0']);novels={}
 for k in ['W073','W217']:
  p=refs[k];mask=~np.isin(ids(p),rest);new=p[mask];private[f'{k}_novel_source_rest_strict']=new;novels[k]={'actual_novel_source_rest_strict_count':len(new),'novel_sorted_pair_sha256':dig(new)}
 totals={};srct={}
 for u in ['cpu_s','wall_s']:
  totals[u]={a:{k:sum(r['per_method_medians'][a][k][u]for r in results)for k in ['setup','query_filter_sort','full_strict_check','total_from_three_stages']}for a in 'AB'}
  srct[u]={s:{a:sum(r['per_method_medians'][a]['total_from_three_stages'][u]for r in results if r['source']==s)for a in 'AB'}for s in ['Willow','GirlA']}
 nr={a:sum(r['per_method_medians'][a]['raw_query_neighbor_occurrences']for r in results)for a in 'AB'};cpu=totals['cpu_s'];rat=cpu['B']['total_from_three_stages']/cpu['A']['total_from_three_stages'];perblock={r['block']:r['per_method_medians']['B']['total_from_three_stages']['cpu_s']/r['per_method_medians']['A']['total_from_three_stages']['cpu_s']for r in results}
 gates={'G1_exact_source_and_timed_order':True,'G2_exact_candidate_ID_parity_all':True,'G3_exact_strict_ID_parity_actual_nonempty_and_novel':all(len(v)>0 for v in refs.values()) and sum(n['actual_novel_source_rest_strict_count']for n in novels.values())>0,'G4_total_CPU_B_at_least20pct_lower':rat<=.80,'G5_each_source_and_block_CPU_noninferior10pct':all(v['B']/v['A']<=1.10 for v in srct['cpu_s'].values())and all(v<=1.10 for v in perblock.values()),'G6_raw_neighbor_occurrences_reduction50pct':nr['B']<=.5*nr['A']}
 np.savez_compressed(D/'private/exact-identity-reference.npz',**private);out={'scope':'Exact original native indexed source ROI, no changed geometry or approximate omission. Source stable face pair occurrences, not physical general/continuous contact certificate.','qualification_sha256':sha(D/'qualification.json'),'prospective_lock_sha256':sha(D/'prospective-lock.sha256'),'environment':{'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,'machine':platform.machine(),'thread_environment':{k:os.environ[k]for k in ENV},'actual_OS_process_threads_final':threads(),'shared_process_RSS_high_water_KiB_before_after': [high0,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss]},'warmup':warm,'blocks':results,'actual_novel_source_rest_pair_counts':novels,'totals_by_stage':totals,'total_CPU_B_over_A':rat,'per_source_total':srct,'per_block_CPU_B_over_A':perblock,'raw_query_occurrences':nr,'raw_B_over_A':nr['B']/nr['A'],'all_blocks_exact_candidate_pairs':sum(len(private[f'{k}_canonical_candidates'])for k in refs),'all_blocks_exact_strict_pairs':sum(map(len,refs.values())),'gates':gates,'passed':all(gates.values()),'private_exact_identity_sha256':sha(D/'private/exact-identity-reference.npz'),'actual_suite_wall_s':time.monotonic()-start};dump(D/'result-private.json',out);print(json.dumps(out,indent=2),flush=True)
if __name__=='__main__':main()
