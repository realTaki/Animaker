"""Source topology custodian: exactly six actual native ring centroid observations; no dense guide computed."""
from pathlib import Path
import os,json,hashlib,time
import numpy as np
from source_chart import SOURCES,rings,sha,dump
D=Path(__file__).parent;ROOT=Path(os.environ['ANIMAKE_NATIVE_SOURCE_ROOT'])
RANKS=np.array([.08,.25,.42,.58,.75,.92])
def arsha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def main():
    out={}
    for k in SOURCES:
        st=time.process_time();rows,meta,data=rings(ROOT,k);good=[];records=[]
        for r in rows:
            N=r['rings'];ids=np.rint(np.linspace(0,N-1,6)).astype(int);assert len(set(ids))==6
            c=data['world_unique'][r['physical_index'][ids]].mean(1)
            ch=np.diff(c,axis=0);l=np.linalg.norm(ch,axis=1)
            if np.any(l<.001):
                angle=0.;ratio=0.
            else:
                b=ch/l[:,None];angle=float(np.rad2deg(np.arccos(np.clip(np.sum(b[1:]*b[:-1],axis=1),-1,1))).max());s=np.linalg.svd(c-c.mean(0),compute_uv=False);ratio=float(s[1]/s[0])
            gates=[bool(np.min(l)>=.001),bool(l.sum()>=.045),bool(angle>=30),bool(ratio>=.05)]
            rec={'owner':r['owner'],'native_source_T':r['T'],'original_rows':N,'observed_centroid_count':6,'withheld_centroid_count':N-6,'observed_chord_sum_mm':float(l.sum()*1000),'observed_max_turn_deg':angle,'observed_second_singular_ratio':ratio,'minimum_observed_chord_mm':float(l.min()*1000),'gates':gates,'qualified':all(gates)}
            records.append(rec)
            if all(gates):good.append((rec,r,ids,c))
        good.sort(key=lambda z:(z[0]['observed_chord_sum_mm'],z[0]['owner']));selected=[]
        if len(good)>=6:
            ix=np.rint(RANKS*(len(good)-1)).astype(int);assert len(set(ix))==6
            for i in ix:
                q,r,ids,c=good[i];N=r['rings'];p=D/'private'/f'{k}-{r["owner"]}-observed.npz';np.savez_compressed(p,observed_ids=ids,observed_C=c,query_t=np.linspace(0,1,N),native_owner=r['owner'],source_sha=np.array(SOURCES[k][1]))
                selected.append({**q,'native_categorical_ring_identity_sha256':arsha(r['physical_index']),'six_observation_file_sha256':sha(p)})
        assert not(set(data['m']._cache)&data['m'].forbidden)
        out[k]={'source_sha256':SOURCES[k][1],**meta,'actual_chart_cue_count':len(records),'qualified_count':len(good),'selected_count':len(selected),'selected':selected,'source_pass':len(selected)==6,'source_original_W_reads':0,'source_held_centroids_computed':0,'qualification_CPU_seconds':time.process_time()-st,'rows':records}
        print(k,{a:b for a,b in out[k].items()if a not in ('rows','selected')},flush=True)
    dump(D/'qualification.json',{'scope':'Actual native topology custody from original geometry/UV, only 6 centroid calculations per actual regular chart. No true dense arc or W or held centroid computation; no A/B.','sources':out,'all_source_pass':all(x['source_pass']for x in out.values()),'actual_predictions':0,'actual_held_centroids_computed':0})
if __name__=='__main__':main()
