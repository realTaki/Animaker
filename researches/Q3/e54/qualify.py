"""Source-only original known major-pair lengths and exactly six measured minor lengths. No held minor computation."""
from pathlib import Path
import os,hashlib,time,numpy as np
from source_chart import SOURCES,rings,sha,dump
D=Path(__file__).parent;ROOT=Path(os.environ['ANIMAKE_NATIVE_SOURCE_ROOT']);RANKS=np.array([.08,.25,.42,.58,.75,.92])
def arsha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def main():
 out={}
 for n in SOURCES:
    st=time.process_time();rs,meta,d=rings(ROOT,n);q=[];good=[]
    for r in rs:
        N=r['rings'];obs=np.rint(np.linspace(0,N-1,6)).astype(int);assert len(set(obs))==6
        p=d['world_unique'][r['physical_index'][obs]]*1000
        a=p[:,2]-p[:,0];b=p[:,3]-p[:,1];la=np.linalg.norm(a,axis=1);lb=np.linalg.norm(b,axis=1)
        if min(la.min(),lb.min())<=.001:
            q.append({'owner':r['owner'],'native_rows':N,'observed_nonzero_chord_gate':False,'qualified':False,'gates':[False,False,False,False,False,False,False]});continue
        stable=bool(np.all(la>=lb)or np.all(lb>=la));pair=(0,2)if np.all(la>=lb) else (1,3);other=(1,3)if pair==(0,2)else (0,2)
        major=la if pair==(0,2)else lb;minor=lb if pair==(0,2)else la
        ratios=minor/major
        ang=np.rad2deg(np.arccos(np.clip(abs(np.sum(a*b,axis=1)/(la*lb)),0,1)))
        mid=np.linalg.norm((p[:,0]+p[:,2]-p[:,1]-p[:,3])*.5,axis=1)
        # Dense ORIGINAL width of already fixed major pair only. Never index hidden complementary minor row.
        ir=r['physical_index'];width=np.linalg.norm(d['world_unique'][ir[:,pair[1]]]-d['world_unique'][ir[:,pair[0]]],axis=1)*1000
        assert np.allclose(width[obs],major,rtol=0,atol=1e-10)
        gates=[True,stable,bool(ang.min()>=70),bool(np.max(mid/major)<=.10),bool(np.ptp(ratios)<=.02),bool(major.max()>=5.),bool(width.min()>.001)]
        z={'owner':r['owner'],'native_T':r['T'],'native_rows':N,'observed_min_chord_mm':float(min(la.min(),lb.min())),'observed_stable_major_axis':stable,'observed_min_unoriented_axis_angle_deg':float(ang.min()),'observed_max_relative_midpoint_disagreement':float(np.max(mid/major)),'observed_aspect_ratio_range':float(np.ptp(ratios)),'observed_median_aspect_ratio':float(np.median(ratios)),'observed_max_major_chord_mm':float(major.max()),'known_dense_major_min_mm':float(width.min()),'six_observed_minor_lengths':6,'true_withheld_minor_lengths':N-6,'gates':gates,'qualified':all(gates)}
        q.append(z)
        if all(gates):good.append((z,r,obs,major,minor,ratios,width,pair,other))
    good.sort(key=lambda v:(v[0]['observed_max_major_chord_mm'],v[0]['owner']));sel=[]
    if len(good)>=6:
        ids=np.rint(RANKS*(len(good)-1)).astype(int);assert len(set(ids))==6
        for i in ids:
            z,r,obs,major,minor,ratios,width,pair,other=good[i];p=D/'private'/f'{n}-{r["owner"]}-observed.npz';np.savez_compressed(p,source_owner=r['owner'],observed_ids=obs,actual_six_minor=minor,actual_six_ratios=ratios,known_major_width=width,query_t=np.linspace(0,1,r['rings']),major_pair=pair,minor_pair=other)
            sel.append({**z,'native_categorical_ring_identity_sha256':arsha(r['physical_index']),'private_observed_known_input_sha256':sha(p)})
    assert not(set(d['m']._cache)&d['m'].forbidden)
    out[n]={'source_sha256':SOURCES[n][1],**meta,'actual_chart_count':len(q),'actual_qualifying_count':len(good),'selected_count':len(sel),'selected':sel,'source_pass':len(sel)==6,'source_hidden_minor_lengths_computed':0,'source_actual_W_reads':0,'qualification_CPU_seconds':time.process_time()-st,'charts':q}
    print(n,{k:v for k,v in out[n].items()if k not in ('selected','charts')},flush=True)
 dump(D/'qualification.json',{'scope':'Original native source topology custody, exactly six observed minor widths, actual dense major chord oracle only; hidden complementary minor lengths not computed; no candidate.','sources':out,'all_sources_pass':all(x['source_pass']for x in out.values()),'actual_held_minor_lengths_computed':0,'actual_predictions':0})
if __name__=='__main__':main()
