"""Independent static verification of source canonical qualification and post-array parity, plus full exact strict predicate on saved pairs.
No timed A/B or broadphase regenerated.
"""
from pathlib import Path
import hashlib,json,numpy as np
from strict_crossing_gate import penetrating
D=Path(__file__).resolve().parent;q=json.loads((D/'qualification.json').read_text());r=json.loads((D/'result-private.json').read_text());a=np.load(D/'private/reference/canonical-source-reference.npz');b=np.load(D/'private/exact-postcanonical-reference.npz');n=0

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dig(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def eq(x,y):
 global n
 if isinstance(x,str):assert x==y
 else:assert np.allclose(x,y,rtol=0,atol=1e-10)
 n+=1

eq(sha(D/'qualification.json'),r['qualification_sha256']);eq(sha(D/'prospective-lock.sha256'),r['prospective_lock_sha256']);eq(sha(D/'broadphase.py'),r['original_e64_exact_broadphase_module_sha256']);eq(sha(D/'private/reference/canonical-source-reference.npz'),r['source_qualification_known_canonical_reference_sha256']);eq(sha(D/'private/exact-postcanonical-reference.npz'),r['private_exact_postcanonical_reference_sha256']);total_test=0;allstrict=0;allnov={s:[]for s in ['PC','Mobile']}
for src,row in zip(q['blocks'],r['blocks']):
 k=row['block'];eq(k,src['block']);p=D/'private/input'/f'{k}.npz';eq(sha(p),src['private_input_sha256']);z=np.load(p);P,F,ch=z['P'],z['F'],z['ch'];eq(dig(F),src['true_original_raw_F_sha256']);eq(ch.all(),True);eq(dig(P),src['actual_raw_pose_geometry_sha256']);c=a[f'{k}_canonical_candidates'];ss=a[f'{k}_canonical_strict'];nv=a[f'{k}_canonical_novel_vs_rest'];eq(dig(c),dig(b[f'{k}_canonical_candidates']));eq(dig(ss),dig(b[f'{k}_canonical_strict']));eq(dig(nv),dig(b[f'{k}_canonical_novel_vs_own_rest']));eq(dig(c),row['exact_reference']['candidate_sha256']);eq(dig(ss),row['exact_reference']['strict_sha256']);eq(dig(nv),row['exact_reference']['novel_sha256']);eq(len(c),row['exact_reference']['candidate_pairs']);eq(len(ss),row['exact_reference']['strict_pairs']);eq(len(nv),row['exact_reference']['novel_count'])
 T=P[F];C=T.mean(1);rad=np.linalg.norm(T-C[:,None],axis=-1).max(1);lo=T.min(1);hi=T.max(1);ii,jj=c.T;eq(np.array_equal(c,np.unique(c,axis=0)),True);eq(np.all(ii<jj),True);eq(np.all(np.linalg.norm(C[ii]-C[jj],axis=1)<=rad[ii]+rad[jj]+1e-12),True);eq(np.all((hi[ii]>=lo[jj])&(hi[jj]>=lo[ii])),True);eq(np.any(F[ii,:,None]==F[jj,None,:]),False)
 truth=[]
 for st in range(0,len(c),4096):
  f=c[st:st+4096];X=T[f[:,0]];Y=T[f[:,1]];truth.append(f[penetrating(X,Y)|penetrating(Y,X)])
 y=np.vstack(truth);eq(dig(y),dig(ss));total_test+=len(c);allstrict+=len(ss)
 base=a[f'{"P0" if src["source"]=="PC"else"M0"}_canonical_strict'];ids=set(map(tuple,base));fresh=np.asarray([p for p in ss if tuple(p)not in ids],dtype=ss.dtype).reshape(-1,2);eq(dig(fresh),dig(nv));allnov[src['source']].append(fresh)
 for arm in 'AB':
  for rep in row['timed_repetitions'][arm]:
   eq(rep['candidate_sha256'],dig(c));eq(rep['strict_sha256'],dig(ss));eq(rep['actual_novel_vs_own_rest_sha256'],dig(nv));eq(rep['actual_novel_vs_own_rest_count'],len(nv));eq(rep['candidate_bytes'],c.nbytes);eq(rep['strict_bytes'],ss.nbytes);eq(rep['process_threads_before_after'],[1,1]);eq(rep['total_from_three_stages']['cpu_s'],sum(rep[h]['cpu_s']for h in ['setup','query_filter_sort','full_strict_check']));eq(rep['total_from_three_stages']['wall_s'],sum(rep[h]['wall_s']for h in ['setup','query_filter_sort','full_strict_check']))
  for unit in ['cpu_s','wall_s']:
   for h in ['setup','query_filter_sort','full_strict_check','total_from_three_stages']:eq(row['per_method_medians'][arm][h][unit],np.median([p[h][unit]for p in row['timed_repetitions'][arm]]))
  eq(row['per_method_medians'][arm]['raw_query_neighbor_occurrences'],np.median([p['raw_query_neighbor_occurrences']for p in row['timed_repetitions'][arm]]))
 for arm in 'AB':eq(len(row['timed_repetitions'][arm]),2)
 eq(row['per_method_medians']['B']['total_from_three_stages']['cpu_s']/row['per_method_medians']['A']['total_from_three_stages']['cpu_s'],r['per_block_CPU_B_over_A'][k]);
for s,novs in allnov.items():
 u=np.unique(np.vstack(novs),axis=0);z=r['actual_source_specific_novel_raw_original_IDs'][s];eq(len(u),z['source_specific_unique_novel_raw_original_pair_ID_count']);eq(dig(u),z['unique_novel_original_ID_sha256']);eq(sum(map(len,novs)),z['source_specific_novel_original_occurrences']);eq(len(u),q['sources'][s]['genuine_canonical_unique_raw_novel_vs_rest'])
for unit in ['cpu_s','wall_s']:
 for arm in 'AB':
  for h in ['setup','query_filter_sort','full_strict_check','total_from_three_stages']:eq(sum(z['per_method_medians'][arm][h][unit]for z in r['blocks']),r['totals_by_stage'][unit][arm][h])
  for s in ['PC','Mobile']:eq(sum(z['per_method_medians'][arm]['total_from_three_stages'][unit]for z in r['blocks']if z['source']==s),r['per_source_total'][unit][s][arm]);
for arm in 'AB':eq(sum(z['per_method_medians'][arm]['raw_query_neighbor_occurrences']for z in r['blocks']),r['raw_query_occurrences'][arm]);
eq(total_test,r['all_blocks_exact_candidate_occurrences']);eq(allstrict,r['all_blocks_exact_strict_occurrences']);eq(r['totals_by_stage']['cpu_s']['B']['total_from_three_stages']/r['totals_by_stage']['cpu_s']['A']['total_from_three_stages'],r['total_CPU_B_over_A']);o={'all_pass':True,'checks':n,'exact_full_saved_canonical_candidate_pairs_recomputed_strict':total_test,'actual_exact_strict_occurrences':allstrict,'actual_source_specific_novel_ID_counts':{s:len(np.unique(np.vstack(v),axis=0))for s,v in allnov.items()},'source_qualification_exact_reference_sha256':sha(D/'private/reference/canonical-source-reference.npz'),'postcanonical_reference_sha256':sha(D/'private/exact-postcanonical-reference.npz'),'result_sha256':sha(D/'result-private.json'),'effective_harness_prelock_sha256':sha(D/'effective-harness-prelock.sha256'),'scope':'Independent static actual geometry/identity arithmetic and full strict predicate over saved original pair universe in 4096-pair chunks; no A/B or timed broadphase regenerated. Exact source-known canonical references and postcomparison both verify.','gates':r['gates']};(D/'independent-aggregate.json').write_text(json.dumps(o,indent=2)+'\n');print(json.dumps(o,indent=2))
