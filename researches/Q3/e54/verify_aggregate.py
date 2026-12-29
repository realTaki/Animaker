"""Independent native original chord metric readback of frozen predictions only."""
import os,subprocess,json
from pathlib import Path
import numpy as np
from source_chart import SOURCES,rings,sha,dump
D=Path(__file__).parent;ROOT=Path(os.environ['ANIMAKE_NATIVE_SOURCE_ROOT'])
def main():
    subprocess.run(['sha256sum','-c','candidate-freeze.sha256'],cwd=D,check=True)
    q=json.loads((D/'qualification.json').read_text());r=json.loads((D/'result.json').read_text());checks=0;mx=0.;actual=0;full=0;swaps=0;pool={a:[]for a in 'AB'};macro={a:[]for a in 'AB'}
    def eq(x,y,tol=1e-10):
        nonlocal mx,checks
        e=abs(float(x)-float(y));mx=max(mx,e);assert e<=tol,(x,y,e);checks+=1
    for n,s in q['sources'].items():
        rs,meta,d=rings(ROOT,n);rr={x['owner']:x for x in rs}
        for z in s['selected']:
            i=z['owner'];rm=rr[i];ir=rm['physical_index'];p=d['world_unique'];v=np.load(D/'private'/f'{n}-{i}-observed.npz');ids=v['observed_ids'];H=np.array([x for x in range(len(ir)) if x not in set(ids.tolist())]);a,b=v['major_pair'];c,f=v['minor_pair']
            # independent actual original chord euclidean distance via hypot on mm vectors
            chord=lambda j,k:np.hypot(np.hypot(*(p[ir[:,j],:2]-p[ir[:,k],:2]).T*1000),(p[ir[:,j],2]-p[ir[:,k],2])*1000)
            major=chord(a,b);minor=chord(c,f);ratio=minor/major
            eq(np.max(abs(major-v['known_major_width'])),0);eq(np.max(abs(minor[ids]-v['actual_six_minor'])),0)
            out=next(y for y in r['sources'][n]['rows']if y['owner']==i)
            sw=int(np.sum(minor[H]>major[H]+1e-6));swaps+=sw;eq(sw,out['held_true_major_identity_swaps'])
            eq(np.ptp(ratio[H]),out['held_actual_ratio_range']);eq(np.ptp(ratio[ids]),out['observed_true_ratio_range'])
            actual+=len(H);full+=len(ir)
            for arm in 'AB':
                g=np.load(D/'private'/f'{arm}-{n}-{i}-predict.npz');pred=g['pred_minor'];rp=g['predicted_ratio'];e=abs(pred[H]-minor[H]);ex=abs(rp[H]-ratio[H]);o=abs(pred[ids]-minor[ids]);w=out[arm]
                rms=lambda x:np.linalg.norm(x)/np.sqrt(len(x))
                eq(rms(e),w['held_RMS_mm']);eq(np.mean(e),w['held_MAE_mm']);eq(np.percentile(e,95),w['held_p95_mm']);eq(max(e),w['held_max_mm']);eq(rms(ex),w['held_ratio_RMS']);eq(rms(o),w['observed_anchor_RMS_mm']);eq(max(o),w['observed_anchor_max_mm']);eq(np.ptp(rp),w['actual_ratio_range'])
                pool[arm].extend(e.tolist());macro[arm].append(rms(e))
    for arm in 'AB':
        a=r['aggregates'][arm];eq(np.mean(macro[arm]),a['native_owner_macro_held_minor_RMS_mm']);eq(np.percentile(pool[arm],95),a['pooled_held_minor_p95_mm']);eq(max(pool[arm]),a['pooled_held_minor_max_mm']);assert len(pool[arm])==actual
    eq(swaps,r['actual_held_major_pair_swaps'])
    dump(D/'independent-readback.json',{'scope':'Independent direct actual original opposite chord lengths using hypot, true original source pairs and already frozen prediction values, no candidate regeneration.','actual_native_chord_rows_read_back':full,'actual_held_unique_minor_lengths':actual,'numeric_reconciliations':checks,'max_numeric_difference':mx,'actual_held_minor_major_swaps':swaps,'candidate_fit_reruns':0})
if __name__=='__main__':main()
