"""True original native held centroid evaluator after candidate seal, source centroid convention only."""
from pathlib import Path
import os,subprocess,json,time,hashlib
import numpy as np
from source_chart import SOURCES,rings,sha,dump
D=Path(__file__).parent;ROOT=Path(os.environ['ANIMAKE_NATIVE_SOURCE_ROOT'])
def arsha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def angles(T,P,h):
    tv=T[h+1]-T[h-1];pv=P[h+1]-P[h-1];tl=np.linalg.norm(tv,axis=1);pl=np.linalg.norm(pv,axis=1);ok=tl>1e-10
    val=np.full(len(h),np.nan);val[ok]=180.
    both=ok&(pl>1e-10);val[both]=np.rad2deg(np.arccos(np.clip(np.sum(tv[both]*pv[both],axis=1)/(tl[both]*pl[both]),-1,1)))
    return val[ok],int(ok.sum()),int((ok&~both).sum())
def overshoot(T,P,ids):
    excess=[];radial=[]
    for i,j in zip(ids[:-1],ids[1:]):
        p=T[i];v=T[j]-p;l=np.linalg.norm(v);assert l>1e-10;v/=l
        tx=T[i:j+1]-p;px=P[i:j+1]-p;ta=tx@v;pa=px@v
        excess.append(float(max(0,ta.min()-pa.min(),pa.max()-ta.max())*1000))
        tr=np.linalg.norm(tx-ta[:,None]*v,axis=1);pr=np.linalg.norm(px-pa[:,None]*v,axis=1);radial.append(float(max(0,pr.max()-tr.max())*1000))
    return max(excess),max(radial)
def main():
    subprocess.run(['sha256sum','-c','prospective-lock.sha256'],cwd=D,check=True);subprocess.run(['sha256sum','-c','candidate-freeze.sha256'],cwd=D,check=True)
    q=json.loads((D/'qualification.json').read_text());assert q['all_source_pass'];cand={a:json.loads((D/f'candidate-{a}.json').read_text())for a in ('A','B')};out={};truth_count=0;actual_rms_pool={a:[]for a in cand};source_count=0
    for n,s in q['sources'].items():
        rows,meta,d=rings(ROOT,n);rs={x['owner']:x for x in rows};record=[]
        for x in s['selected']:
            r=rs[x['owner']];assert arsha(r['physical_index'])==x['native_categorical_ring_identity_sha256'];T=d['world_unique'][r['physical_index']].mean(1)
            obs=np.load(D/'private'/f'{n}-{r["owner"]}-observed.npz');ids=obs['observed_ids'];tt=obs['query_t'];assert np.array_equal(T[ids],obs['observed_C'])
            H=np.setdiff1d(np.arange(len(T)),ids);truth_count+=len(H);source_count+=1
            arc=np.linalg.norm(np.diff(T,axis=0),axis=1).sum();assert arc>.045
            rec={'owner':r['owner'],'actual_known_rows':len(T),'withheld_rows':len(H),'actual_source_sampled_arc_mm':float(arc*1000),'A':[],'B':[]}
            for a in cand:
                ca=next(y for y in cand[a]['rows']if y['source']==n and y['owner']==r['owner']);p=D/'private'/f'{a}-{n}-{r["owner"]}-predict.npz';assert sha(p)==ca['prediction_sha256'];p=np.load(p);assert np.array_equal(p['observed_ids'],ids) and np.array_equal(p['query_t'],tt)
                pred=p['pred'];assert pred.shape==(4,len(T),3)
                for i,P in enumerate(pred):
                    e=np.linalg.norm(P[H]-T[H],axis=1)*1000;eq=np.linalg.norm(P[H]-pred[0,H],axis=1)*1000;ang,den,zero=angles(T,P,H);over,radial=overshoot(T,P,ids);p_arc=np.linalg.norm(np.diff(P,axis=0),axis=1).sum()
                    st={'frame':i,'source_held_count':len(H),'held_RMS_mm':float(np.sqrt(np.mean(e**2))),'held_p95_mm':float(np.quantile(e,.95)),'held_max_mm':float(e.max()),'held_MAE_mm':float(e.mean()),'equivariance_RMS_mm':float(np.sqrt(np.mean(eq**2))),'equivariance_max_mm':float(eq.max()),'held_tangent_mean_deg':float(ang.mean())if den else None,'truth_defined_tangent_count':den,'predicted_zero_tangent_count':zero,'arc_relative_abs_error_pct':float(abs(p_arc/arc-1)*100),'chord_longitudinal_excess_mm':over,'chord_radial_excess_mm':radial,'observed_anchor_max_mm':float(np.max(np.linalg.norm(P[ids]-T[ids],axis=1))*1000)}
                    rec[a].append(st);actual_rms_pool[a].append(e)
            record.append(rec)
        out[n]={'actual_owner_count':len(record),'actual_withheld_centroids':sum(x['withheld_rows']for x in record),'rows':record,'source_original_W_reads':0}
    def vals(a,key,frames=(0,1,2,3),n=None):
        return [y[key]for src,z in out.items()if n is None or src==n for r in z['rows']for y in r[a]if y['frame']in frames]
    def macro(a,key,frames=(0,1,2,3),n=None):return float(np.mean(vals(a,key,frames,n)))
    ag={}
    for a in cand:
        ag[a]={'macro_native_RMS_mm':macro(a,'held_RMS_mm',(0,)),'macro_all_frame_RMS_mm':macro(a,'held_RMS_mm'),'pooled_all_frame_p95_mm':float(np.quantile(np.concatenate(actual_rms_pool[a]),.95)),'macro_frame_reexpression_RMS_mm':macro(a,'equivariance_RMS_mm',(1,2,3)),'max_frame_reexpression_mm':max(vals(a,'equivariance_max_mm',(1,2,3))),'macro_held_tangent_deg':macro(a,'held_tangent_mean_deg'),'macro_sampled_arc_error_pct':macro(a,'arc_relative_abs_error_pct'),'max_longitudinal_excess_mm':max(vals(a,'chord_longitudinal_excess_mm')),'max_radial_excess_mm':max(vals(a,'chord_radial_excess_mm')),'observed_anchor_max_mm':max(vals(a,'observed_anchor_max_mm')),'per_source_macro_all_frame_RMS_mm':{n:macro(a,'held_RMS_mm',n=n)for n in out},'aggregate_candidate_CPU_seconds':sum(z['candidate_CPU_seconds_4_frames']for z in cand[a]['rows'])}
    A,B=ag['A'],ag['B']
    tangent_support=all(v['truth_defined_tangent_count']>=.9*r['withheld_rows']and v['predicted_zero_tangent_count']==0 for s in out.values()for r in s['rows']for a in cand for v in r[a])
    gates={
      'exact_actual_matched_source_and_observed_anchors':source_count==12 and truth_count==sum(x['withheld_centroid_count']for s in q['sources'].values()for x in s['selected'])and max(A['observed_anchor_max_mm'],B['observed_anchor_max_mm'])<=1e-6,
      'actual_equivariance_and_nonzero_A_frame_dependence':B['max_frame_reexpression_mm']<=1e-6 and A['macro_frame_reexpression_RMS_mm']>=.1,
      'native_basis_held_RMS_noninferiority':B['macro_native_RMS_mm']<=min(1.05*A['macro_native_RMS_mm'],A['macro_native_RMS_mm']+.1),
      'all_frames_actual_held_RMS_reduction':B['macro_all_frame_RMS_mm']<=.9*A['macro_all_frame_RMS_mm'] and A['macro_all_frame_RMS_mm']-B['macro_all_frame_RMS_mm']>=.1,
      'per_source_all_frames_noninferiority':all(B['per_source_macro_all_frame_RMS_mm'][n]<=1.05*A['per_source_macro_all_frame_RMS_mm'][n]for n in out),
      'held_all_frames_p95_noninferiority':B['pooled_all_frame_p95_mm']<=1.05*A['pooled_all_frame_p95_mm'],
      'defined_held_tangent_noninferiority':tangent_support and B['macro_held_tangent_deg']<=A['macro_held_tangent_deg']+2,
      'sampled_source_arc_error_noninferiority':B['macro_sampled_arc_error_pct']<=A['macro_sampled_arc_error_pct']+1,
      'actual_source_interval_longitudinal_overshoot_bound':B['max_longitudinal_excess_mm']<=min(A['max_longitudinal_excess_mm']+1,5)}
    dump(D/'result.json',{'scope':'Actual original source native centroid rows and same native categorical gauge after both 4-frame predictions sealed; rigid re-expressions same real observed data. Guide only, not exterior or image or art.','source_count':len(out),'actual_native_owner_count':source_count,'actual_withheld_centroids':truth_count,'same_guide_frames':4,'sources':out,'aggregates':ag,'gates':{k:bool(v)for k,v in gates.items()},'pass_count':sum(gates.values())})
    print(ag,gates,flush=True)
if __name__=='__main__':main()
