"""Independent static audit of frozen exact identity arrays + full canonical strict predicate on saved pair universe.
No radius-bucket method or timed broadphase rerun; original full unmodified candidate parity already checked in compare.py.
"""
from pathlib import Path
import hashlib,json,numpy as np
from strict_crossing_gate import penetrating
D=Path(__file__).resolve().parent;q=json.loads((D/'qualification.json').read_text());r=json.loads((D/'result-private.json').read_text());d=np.load(D/'private/exact-identity-reference.npz');n=0

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dig(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def eq(x,y):
 global n
 if isinstance(x,str):assert x==y
 else:assert np.allclose(x,y,atol=1e-10,rtol=0)
 n+=1

eq(sha(D/'qualification.json'),r['qualification_sha256']);eq(sha(D/'prospective-lock.sha256'),r['prospective_lock_sha256']);eq(sha(D/'private/exact-identity-reference.npz'),r['private_exact_identity_sha256']);total_check=0;stricts={}
for z,row in zip(q['blocks'],r['blocks']):
 k=row['block'];eq(k,z['block']);p=D/'private/input'/f'{k}.npz';eq(sha(p),z['private_input_sha256']);v=np.load(p);P,F,ch=v['P'],v['F'],v['ch'];eq(dig(F),z['source_stable_face_indices_sha256']);eq(dig(ch),z['source_original_ROI_sha256']);b=d[f'{k}_canonical_candidates'];s=d[f'{k}_canonical_strict'];stricts[k]=s;eq(dig(b),row['exact_reference']['candidate_sha256']);eq(dig(s),row['exact_reference']['strict_sha256']);eq(len(b),row['exact_reference']['candidate_pairs']);eq(len(s),row['exact_reference']['strict_pairs']);eq(np.array_equal(b,np.unique(b,axis=0)),True);eq(np.all(b[:,0]<b[:,1]),True);eq(np.all(ch[b].any(1)),True);T=P[F];C=T.mean(1);R=np.linalg.norm(T-C[:,None],axis=-1).max(1);lo=T.min(1);hi=T.max(1);u,w=b.T;eq(np.all(np.linalg.norm(C[u]-C[w],axis=1)<=R[u]+R[w]+1e-12),True);eq(np.all((hi[u]>=lo[w])&(lo[u]<=hi[w])),True);eq(np.any(F[u,:,None]==F[w,None,:]),False)
 # Evaluate all original exact saved conservative pair labels, chunked differently than timed code.
 truth=[]
 for i in range(0,len(b),4096):
  bb=b[i:i+4096];A=T[bb[:,0]];B=T[bb[:,1]];truth.append(bb[penetrating(A,B)|penetrating(B,A)])
 y=np.vstack(truth);eq(dig(y),dig(s));total_check+=len(b)
 for a in 'AB':
  for rep in row['timed_repetitions'][a]:eq(rep['candidate_sha256'],dig(b));eq(rep['strict_sha256'],dig(s));eq(rep['candidate_bytes'],b.nbytes);eq(rep['strict_bytes'],s.nbytes);eq(rep['process_threads_before_after'],[1,1]);eq(rep['total_from_three_stages']['cpu_s'],sum(rep[h]['cpu_s']for h in ['setup','query_filter_sort','full_strict_check']));eq(rep['total_from_three_stages']['wall_s'],sum(rep[h]['wall_s']for h in ['setup','query_filter_sort','full_strict_check']))
  for unit in ['cpu_s','wall_s']:
   for stage in ['setup','query_filter_sort','full_strict_check','total_from_three_stages']:eq(row['per_method_medians'][a][stage][unit],np.median([rep[stage][unit]for rep in row['timed_repetitions'][a]]))
  eq(row['per_method_medians'][a]['raw_query_neighbor_occurrences'],np.median([rep['raw_query_neighbor_occurrences']for rep in row['timed_repetitions'][a]]))
rest=set(map(tuple,stricts['W0']))
for k in ['W073','W217']:
 s=stricts[k];new=np.array([x for x in s if tuple(x)not in rest],dtype=s.dtype).reshape(-1,2);eq(dig(new),r['actual_novel_source_rest_pair_counts'][k]['novel_sorted_pair_sha256']);eq(dig(new),dig(d[f'{k}_novel_source_rest_strict']));eq(len(new),r['actual_novel_source_rest_pair_counts'][k]['actual_novel_source_rest_strict_count'])
for u in ['cpu_s','wall_s']:
 for a in 'AB':
  for k in ['setup','query_filter_sort','full_strict_check','total_from_three_stages']:eq(sum(x['per_method_medians'][a][k][u]for x in r['blocks']),r['totals_by_stage'][u][a][k]);
for a in 'AB':eq(sum(x['per_method_medians'][a]['raw_query_neighbor_occurrences']for x in r['blocks']),r['raw_query_occurrences'][a])
for row in r['blocks']:
 rr=[row['per_method_medians'][a]['total_from_three_stages']['cpu_s']for a in 'AB'];eq(rr[1]/rr[0],r['per_block_CPU_B_over_A'][row['block']])
eq(total_check,r['all_blocks_exact_candidate_pairs']);eq(sum(map(len,stricts.values())),r['all_blocks_exact_strict_pairs']);o={'all_pass':True,'checks':n,'actual_full_saved_candidate_pairs_strict_recomputed':total_check,'scope':'Independent static array/aggregate readback, exact full strict predicate chunked over all saved candidate pairs; no A/B or timed broadphase regenerated. Canonical candidate arrays originally independently checked in compare.py.','result_sha256':sha(D/'result-private.json'),'exact_identity_sha256':sha(D/'private/exact-identity-reference.npz'),'gates':r['gates']};(D/'independent-aggregate.json').write_text(json.dumps(o,indent=2)+'\n');print(json.dumps(o,indent=2))
