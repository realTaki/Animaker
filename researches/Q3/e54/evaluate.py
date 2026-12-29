"""Actual source hidden complementary chord lengths only after both candidates freeze."""
from pathlib import Path
import os,subprocess,json,hashlib,numpy as np
from source_chart import SOURCES,rings,sha,dump
D=Path(__file__).parent;ROOT=Path(os.environ['ANIMAKE_NATIVE_SOURCE_ROOT'])
def arsha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def main():
 subprocess.run(['sha256sum','-c','prospective-lock.sha256'],cwd=D,check=True);subprocess.run(['sha256sum','-c','candidate-freeze.sha256'],cwd=D,check=True)
 q=json.loads((D/'qualification.json').read_text());assert q['all_sources_pass'];cands={a:json.loads((D/f'candidate-{a}.json').read_text())for a in 'AB'}
 out={};pool={a:[]for a in 'AB'};poolratio={a:[]for a in 'AB'};truth_count=0;observed_count=0;swaps=0;maxwidth=0.;maxminor=0.;controls={a:[]for a in 'AB'}
 for n,s in q['sources'].items():
    rs,_,d=rings(ROOT,n);rr={z['owner']:z for z in rs};rows=[]
    for z in s['selected']:
        r=rr[z['owner']];assert arsha(r['physical_index'])==z['native_categorical_ring_identity_sha256'];N=r['rings'];p=D/'private'/f'{n}-{z["owner"]}-observed.npz';assert sha(p)==z['private_observed_known_input_sha256'];v=np.load(p);obs=v['observed_ids'];H=np.setdiff1d(np.arange(N),obs);pair=v['major_pair'];other=v['minor_pair'];width=v['known_major_width'];assert tuple(pair)in ((0,2),(1,3))and set(pair).isdisjoint(other)
        ir=r['physical_index'];P=d['world_unique'];known_major=np.linalg.norm(P[ir[:,pair[0]]]-P[ir[:,pair[1]]],axis=1)*1000;true=np.linalg.norm(P[ir[:,other[0]]]-P[ir[:,other[1]]],axis=1)*1000
        ewidth=float(np.max(abs(known_major-width)));emi=float(np.max(abs(true[obs]-v['actual_six_minor'])));assert max(ewidth,emi)<=1e-8;maxwidth=max(maxwidth,ewidth);maxminor=max(maxminor,emi);truth_count+=len(H);observed_count+=len(obs);rswap=int(np.sum(true[H]>known_major[H]+1e-6));swaps+=rswap
        ratio=true/known_major;row={'owner':r['owner'],'native_rows':N,'actual_held_minor_count':len(H),'observed_minor_count':len(obs),'held_true_major_identity_swaps':rswap,'held_actual_minor_chord_min_mm':float(true[H].min()),'held_actual_minor_chord_max_mm':float(true[H].max()),'held_actual_ratio_range':float(np.ptp(ratio[H])),'observed_true_ratio_range':float(np.ptp(ratio[obs]))}
        for arm in 'AB':
            z0=next(x for x in cands[arm]['rows']if x['source']==n and x['owner']==r['owner']);p=D/'private'/f'{arm}-{n}-{r["owner"]}-predict.npz';assert sha(p)==z0['prediction_sha256'];g=np.load(p);pred=g['pred_minor'];pr=g['predicted_ratio'];assert np.array_equal(g['observed_ids'],obs)and np.array_equal(g['query_t'],v['query_t'])and len(pred)==N and np.isfinite(pred).all() and np.all(pred>0);assert np.array_equal(pred,pr*width)
            e=abs(pred[H]-true[H]);ex=abs(pr[H]-ratio[H]);o=abs(pred[obs]-true[obs]);pool[arm].extend(e);poolratio[arm].extend(ex);controls[arm].append(z0['ratio_data_controls'])
            row[arm]={'held_RMS_mm':float(np.sqrt(np.mean(e*e))),'held_MAE_mm':float(e.mean()),'held_p95_mm':float(np.quantile(e,.95)),'held_max_mm':float(e.max()),'held_ratio_RMS':float(np.sqrt(np.mean(ex*ex))),'observed_anchor_RMS_mm':float(np.sqrt(np.mean(o*o))),'observed_anchor_max_mm':float(o.max()),'actual_ratio_range':float(np.ptp(pr)),'ratio_data_controls':z0['ratio_data_controls'],'actual_candidate_CPU_seconds':z0['actual_candidate_CPU_seconds']}
        rows.append(row)
    out[n]={'actual_held_minor_count':sum(x['actual_held_minor_count']for x in rows),'actual_native_chart_count':len(rows),'actual_held_pair_swaps':sum(x['held_true_major_identity_swaps']for x in rows),'rows':rows}
 def vals(a,key,n=None):return [r[a][key]for src,s in out.items()if n is None or src==n for r in s['rows']]
 def avg(a,key,n=None):return float(np.mean(vals(a,key,n)))
 ag={}
 for a in 'AB':
    ag[a]={'native_owner_macro_held_minor_RMS_mm':avg(a,'held_RMS_mm'),'pooled_held_minor_p95_mm':float(np.quantile(pool[a],.95)),'pooled_held_minor_max_mm':float(max(pool[a])),'native_owner_macro_ratio_RMS':avg(a,'held_ratio_RMS'),'pooled_ratio_RMS':float(np.sqrt(np.mean(np.array(poolratio[a])**2))),'native_owner_macro_observed_anchor_RMS_mm':avg(a,'observed_anchor_RMS_mm'),'observed_anchor_max_mm':max(vals(a,'observed_anchor_max_mm')),'per_source_owner_macro_held_minor_RMS_mm':{n:avg(a,'held_RMS_mm',n)for n in out},'observed_ratio_controls_total':sum(controls[a]),'total_candidate_CPU_seconds':sum(vals(a,'actual_candidate_CPU_seconds'))}
 A,B=ag['A'],ag['B'];n0=sum(s['actual_native_chart_count']for s in out.values())
 gates={
 'fixed_actual_source_exact_known_major_and_observed_minor':n0==12 and observed_count==72 and truth_count==sum(z['true_withheld_minor_lengths']for s in q['sources'].values()for z in s['selected']) and max(maxwidth,maxminor)<=1e-8,
 'exact_source_observed_A_and_constant_B_control_economy':A['observed_anchor_max_mm']<=1e-6 and A['observed_ratio_controls_total']==72 and B['observed_ratio_controls_total']==12 and max(vals('B','actual_ratio_range'))<=1e-12,
 'true_held_same_original_major_axis':swaps==0,
 'held_macro_RMS_practical_noninferiority':B['native_owner_macro_held_minor_RMS_mm']<=min(A['native_owner_macro_held_minor_RMS_mm']+.05,.15),
 'held_both_source_macro_RMS_noninferiority':all(B['per_source_owner_macro_held_minor_RMS_mm'][n]<=min(A['per_source_owner_macro_held_minor_RMS_mm'][n]+.05,.20)for n in out),
 'held_pooled_p95_practical_bound':B['pooled_held_minor_p95_mm']<=min(A['pooled_held_minor_p95_mm']+.10,.25),
 'held_worst_actual_minor_chord_bound':B['pooled_held_minor_max_mm']<=.50,
 'B_measured_six_anchor_residual_bound':B['native_owner_macro_observed_anchor_RMS_mm']<=.10 and B['observed_anchor_max_mm']<=.35}
 dump(D/'result.json',{'scope':'Same original known dense major chord lengths and exact complementary source held minor chord lengths after both scalar predictions frozen. Opposite chord proxy only, no geometry/model/image/contact claim.','actual_native_chart_count':n0,'actual_observed_minor_lengths':observed_count,'actual_withheld_minor_lengths':truth_count,'actual_held_major_pair_swaps':swaps,'source_known_major_readback_max_mm':maxwidth,'source_actual_observed_minor_readback_max_mm':maxminor,'sources':out,'aggregates':ag,'gates':{k:bool(v)for k,v in gates.items()},'pass_count':sum(gates.values())})
 print(ag,gates,flush=True)
if __name__=='__main__':main()
