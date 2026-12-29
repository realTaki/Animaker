"""Preselect actual source geometry chart roster without any JOINT/WEIGHT row decode."""
import os,json,hashlib
from pathlib import Path
import numpy as np
from native_profiles import SOURCES,rings,dump,sha
from skin_ops import raw_map,chart_geometry
D=Path(__file__).parent;R=Path(os.environ['ANIMAKE_NATIVE_SOURCE_ROOT'])
def arsha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def main():
    out={}
    for n in SOURCES:
        rows,meta,data=rings(R,n);refs,surf=raw_map(data);ok=[];raw_count=0
        for r in rows:
            if r['rails']!=4 or r['rings']<24:continue
            raw_count+=1
            try:g=chart_geometry(data,r,refs,surf)
            except AssertionError:continue
            if not g['donor_unique']:continue
            ok.append((r,g))
        ok=sorted(ok,key=lambda z:(z[0]['arc_m'],z[0]['owner']))
        selected=[]
        if len(ok)>=6:
            inds=np.rint(np.array([.08,.25,.42,.58,.75,.92])*(len(ok)-1)).astype(int)
            assert len(set(inds))==6
            for i in inds:
                r,g=ok[i];selected.append({'owner':r['owner'],'native_T':r['T'],'rings':r['rings'],'arc_m':r['arc_m'],'donor_rows':g['donor_rows'].tolist(),'physical_ring_sha256':arsha(g['physical']),'local_raw_chart_position_sha256':arsha(g['native_local_P']),'chart_native_faces_sha256':arsha(g['chart_F']),'source_skin_index':g['skin_index'],'native_joint_palette_sha256':arsha(g['joints']),'native_IBMs_sha256':arsha(g['ibm'])})
        assert not(set(data['m']._cache)&data['m'].forbidden)
        p=D/'private'/f'{n}-geometry-roster.json';dump(p,{'source_sha256':SOURCES[n][1],'selected':selected})
        out[n]={**meta,'source_sha256':SOURCES[n][1],'native_four_rail_rows_ge24':raw_count,'same_skin_unique_donor_eligible_count':len(ok),'geometry_preselected_count':len(selected),'geometry_roster_sha256':sha(p),'all_true_source_weight_rows_decoded':0,'source_gate_pass':len(selected)==6}
        print(n,out[n],flush=True)
    dump(D/'geometry-qualification.json',{'scope':'Native exact geometry-only source chart roster, original JOINTS/WEIGHTS untouched; donor selection fixed prior to source W observations','sources':out,'all_geometry_pass':all(v['source_gate_pass']for v in out.values())})
if __name__=='__main__':main()
