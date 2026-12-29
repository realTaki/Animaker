"""Q9/e64 exact unchanged broadphase module; source-known novel full-body raw PC/Mobile states and fixed timed repetitions."""
from pathlib import Path
import os,sys,platform,resource,time,json,hashlib,numpy as np,scipy
import strict_crossing_gate as canon
import broadphase as module
from broadphase import timed_a,timed_b,strict,stamp,elapsed
D=Path(__file__).resolve().parent
ENV=['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'];assert all(os.environ.get(k)=='1'for k in ENV)
CANON='21ffac1bfb38eb94ba8c066911c193da1b5b05a8484c00a01f5659f9583031e8';PIN='e1ab02dd414e7a2b6a253490a37814f26536cc0a23b0c68cc25928f6cce979e9'
ROSTER=[('P0','PC','ABBA'),('PE841','PC','BAAB'),('PK943','PC','ABBA'),('PC913','PC','BAAB'),('M0','Mobile','ABBA'),('ME841','Mobile','BAAB'),('MK943','Mobile','ABBA'),('MC913','Mobile','BAAB')]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dig(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def dump(p,d):Path(p).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def threads():return int(next(x.split(':')[1]for x in Path('/proc/self/status').read_text().splitlines()if x.startswith('Threads:')))
def pack(a,b):return {'candidate_pairs':len(a),'strict_pairs':len(b),'candidate_bytes':a.nbytes,'strict_bytes':b.nbytes,'candidate_sha256':dig(a),'strict_sha256':dig(b)}
def one(P,F,ch,a):
 before=threads();c,r=(timed_a if a=='A'else timed_b)(P,F,ch);d,s=strict(P,F,c);after=threads();r.update(pack(c,d));r['full_strict_check']=s;r['total_from_three_stages']={u:sum(r[k][u]for k in ['setup','query_filter_sort','full_strict_check'])for u in ['cpu_s','wall_s']};r['process_threads_before_after']=[before,after];assert before==after==1;return r,c,d

def ids(p):return (p[:,0].astype(np.int64)<<32)|p[:,1].astype(np.int64)
def novel(s,rest):return s[~np.isin(ids(s),ids(rest))]
def main():
 start=time.monotonic();assert not(D/'result-private.json').exists();assert sha(canon.__file__)==CANON and sha(module.__file__)==PIN and threads()==1
 q=json.loads((D/'qualification.json').read_text());assert q['qualified']and not q['radius_bucket_B_run']and not q['new_timed_A_B_run'];refp=D/'private/reference/canonical-source-reference.npz';assert sha(refp)==q['canonical_reference_sha256'];src_ref=np.load(refp);inputs={};qmap={}
 for r in q['blocks']:
  k=r['block'];p=D/'private/input'/f'{k}.npz';assert sha(p)==r['private_input_sha256'];z=np.load(p);P,F,ch=[z[h]for h in ('P','F','ch')];assert dig(P)==r['actual_raw_pose_geometry_sha256']and dig(F)==r['true_original_raw_F_sha256']and ch.all() and len(ch)==len(F);inputs[k]=(P,F,ch);qmap[k]=r;assert dig(src_ref[f'{k}_canonical_candidates'])==r['canonical_known_candidate_sha256']and dig(src_ref[f'{k}_canonical_strict'])==r['canonical_known_strict_sha256']and dig(src_ref[f'{k}_canonical_novel_vs_own_rest'])==r['canonical_known_novel_vs_own_rest_sha256']
 assert list(inputs)==[k for k,_,_ in ROSTER];rest={'PC':src_ref['P0_canonical_strict'],'Mobile':src_ref['M0_canonical_strict']};high0=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
 # Fixed original Mobile rest warm-up exactly once each, excluded from timing totals.
 P,F,ch=inputs['M0'];wa,ca,sa=one(P,F,ch,'A');wb,cb,sb=one(P,F,ch,'B');assert np.array_equal(ca,cb)and np.array_equal(sa,sb)and np.array_equal(ca,src_ref['M0_canonical_candidates'])and np.array_equal(sa,src_ref['M0_canonical_strict']);warm={'source':'M0','excluded_from_comparative_timing':True,'A':wa,'B':wb};print('warm parity',pack(ca,sa),flush=True)
 results=[];private={};stricts={};ns={}
 for k,n,order in ROSTER:
  P,F,ch=inputs[k];ar,br,nr=[src_ref[f'{k}_{a}']for a in ['canonical_candidates','canonical_strict','canonical_novel_vs_own_rest']];rr={a:[]for a in 'AB'};baseline=None
  for a in order:
   r,c,s=one(P,F,ch,a);new=novel(s,rest[n]);assert np.array_equal(c,ar)and np.array_equal(s,br)and np.array_equal(new,nr)and c.dtype==ar.dtype and s.dtype==br.dtype and new.dtype==nr.dtype;r['actual_novel_vs_own_rest_count']=len(new);r['actual_novel_vs_own_rest_sha256']=dig(new);rr[a].append(r)
   if baseline is None:baseline=(c,s,new)
   else:assert all(np.array_equal(x,y)for x,y in zip(baseline,(c,s,new)))
   print(k,a,'rep',len(rr[a]),r,flush=True)
  assert all(len(rr[a])==2 for a in 'AB');cc,ss,nn=baseline
  tick=stamp();ref=canon.candidates(P,F,ch);at=elapsed(tick);t=P[F];x=canon.penetrating(t[ref[:,0]],t[ref[:,1]])|canon.penetrating(t[ref[:,1]],t[ref[:,0]]);labels=ref[x];new=novel(labels,rest[n]);assert np.array_equal(ref,cc)and np.array_equal(labels,ss)and np.array_equal(new,nn)and ref.dtype==cc.dtype and labels.dtype==ss.dtype and new.dtype==nn.dtype
  stricts[k]=labels;ns[k]=new;private[f'{k}_canonical_candidates']=ref;private[f'{k}_canonical_strict']=labels;private[f'{k}_canonical_novel_vs_own_rest']=new
  med={a:{**{h:{u:float(np.median([x[h][u]for x in rr[a]]))for u in ['cpu_s','wall_s']}for h in ['setup','query_filter_sort','full_strict_check','total_from_three_stages']},'raw_query_neighbor_occurrences':int(np.median([x['raw_query_neighbor_occurrences']for x in rr[a]])),'max_raw_neighbors_single_selected_face':int(np.median([x['max_raw_neighbors_single_selected_face']for x in rr[a]]))}for a in 'AB'}
  assert all(rr[a][0]['raw_query_neighbor_occurrences']==rr[a][1]['raw_query_neighbor_occurrences']for a in 'AB');out={'block':k,'source':n,'timed_order':order,'actual_known_source_reference_prequalification':{'candidate_sha256':dig(ar),'strict_sha256':dig(br),'novel_sha256':dig(nr)},'exact_reference':{**pack(ref,labels),'novel_count':len(new),'novel_sha256':dig(new)},'untimed_postcanonical_broadphase_audit':at,'timed_repetitions':rr,'per_method_medians':med,'exact_all_A_B_repeats_and_both_canonical_references_parity':True};results.append(out);print('verified',k,out['exact_reference'],flush=True)
 totals={};srct={}
 for u in ['cpu_s','wall_s']:
  totals[u]={a:{h:sum(z['per_method_medians'][a][h][u]for z in results)for h in ['setup','query_filter_sort','full_strict_check','total_from_three_stages']}for a in 'AB'};srct[u]={s:{a:sum(z['per_method_medians'][a]['total_from_three_stages'][u]for z in results if z['source']==s)for a in 'AB'}for s in ['PC','Mobile']}
 raw={a:sum(z['per_method_medians'][a]['raw_query_neighbor_occurrences']for z in results)for a in 'AB'};ct=totals['cpu_s'];ratio=ct['B']['total_from_three_stages']/ct['A']['total_from_three_stages'];pb={z['block']:z['per_method_medians']['B']['total_from_three_stages']['cpu_s']/z['per_method_medians']['A']['total_from_three_stages']['cpu_s']for z in results}
 nv={};
 for n in ['PC','Mobile']:
  a=np.unique(np.vstack([ns[k]for k,s,_ in ROSTER if s==n]),axis=0);assert len(a)==q['sources'][n]['genuine_canonical_unique_raw_novel_vs_rest'];nv[n]={'source_specific_unique_novel_raw_original_pair_ID_count':len(a),'source_specific_novel_original_occurrences':sum(len(ns[k])for k,s,_ in ROSTER if s==n),'unique_novel_original_ID_sha256':dig(a)}
 g={'G1_exact_source_full_raw_domains_and_timed_order':True,'G2_all_candidate_IDs_exact_A_B_and_both_canonical_references':True,'G3_all_strict_and_novel_IDs_exact_actual_novel_each_source':all(len(x)>0 for x in stricts.values())and all(s['source_specific_unique_novel_raw_original_pair_ID_count']>0 for s in nv.values()),'G4_total_CPU_B_20pct_lower':ratio<=.8,'G5_each_source_and_block_CPU_noninferior10pct':all(v['B']/v['A']<=1.10 for v in srct['cpu_s'].values())and all(v<=1.10 for v in pb.values()),'G6_total_raw_neighbor_occurrence_reduction50pct':raw['B']<=.5*raw['A']}
 p=D/'private/exact-postcanonical-reference.npz';np.savez_compressed(p,**private);out={'scope':'Actual CC0 independently authored native PC/Mobile whole-body raw original indexed strict predicate, actual native diagnostic moving-contact novelty. Exact e64 five radius bins code unchanged, no e65 source-physical adjacency semantics, no source geometry change.','qualification_sha256':sha(D/'qualification.json'),'prospective_lock_sha256':sha(D/'prospective-lock.sha256'),'original_e64_exact_broadphase_module_sha256':sha(module.__file__),'source_qualification_known_canonical_reference_sha256':sha(refp),'environment':{'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,'machine':platform.machine(),'thread_environment':{k:os.environ[k]for k in ENV},'actual_process_threads_final':threads(),'shared_process_RSS_high_water_KiB_before_after':[high0,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss]},'warmup':warm,'blocks':results,'actual_source_specific_novel_raw_original_IDs':nv,'totals_by_stage':totals,'per_source_total':srct,'total_CPU_B_over_A':ratio,'per_block_CPU_B_over_A':pb,'raw_query_occurrences':raw,'raw_B_over_A':raw['B']/raw['A'],'all_blocks_exact_candidate_occurrences':sum(len(private[f'{k}_canonical_candidates'])for k in ns),'all_blocks_exact_strict_occurrences':sum(map(len,stricts.values())),'gates':g,'passed':all(g.values()),'private_exact_postcanonical_reference_sha256':sha(p),'actual_suite_wall_s':time.monotonic()-start};dump(D/'result-private.json',out);print(json.dumps(out,indent=2),flush=True)
if __name__=='__main__':main()
