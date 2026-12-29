"""Fixed actual original source geometry and independent reference only; no A/B execution."""
from pathlib import Path
import time,numpy as np
from source_geometry import SOURCES,FRACTIONS,source,sha,dump,arsha
from reference_geometry import reference
D=Path(__file__).parent
def main():
    res={}
    for name in SOURCES:
        st=time.process_time();obs,meta=source(name);rows=[]
        for k,z in obs.items():
            p=D/'private'/f'{name}-{k}-source.npz';np.savez_compressed(p,Q=z['Q'],F=z['F'],planes=z['planes'],source_face_ids=z['source_face_ids'],source_physical_ids=z['source_physical_ids'])
            refs=[];g=bool(meta['source_native_duplicate_rest_max_m']<=1e-8 and z['native_closed_Euler2'] and z['min_face_area_mm2']>1e-12 and z['PCA_span_mm']>=45 and z['PCA_elongation']>=1.5)
            for i,pl in enumerate(z['planes']):
                r=reference(z['Q'],z['F'],pl,z['native_orientation_consistent'])
                r['plane_index']=i;r['extent_fraction']=float(FRACTIONS[i]);r['source_graph_qualified']=bool(r['crossing_T']>=8 and r['min_actual_source_plane_vertex_distance_mm']>1e-7 and r['closed_graph'] and g)
                refs.append(r)
            out={a:b for a,b in z.items()if a not in ('Q','F','planes','source_face_ids','source_physical_ids')}
            out.update({'owner':k,'source_qualification_pass':g,'fixed_planes':refs,'reference_graph_pass_count':sum(r['source_graph_qualified']for r in refs),'reference_area_pass_count':sum(r['source_graph_qualified']and r['reference_area_qualified']for r in refs),'private_source_input_sha256':sha(p),'private_source_face_identity_hash':arsha(z['source_face_ids'])})
            rows.append(out);print(name,k,{a:b for a,b in out.items()if a!='fixed_planes'},flush=True)
        G=sum(z['reference_graph_pass_count']for z in rows);A=sum(z['reference_area_pass_count']for z in rows)
        res[name]={**meta,'actual_fixed_owners':len(rows),'actual_fixed_plane_count':len(rows)*7,'reference_graph_pass_count':G,'reference_area_pass_count':A,'actual_source_CPU_seconds':time.process_time()-st,'owners':rows}
    total=sum(z['reference_area_pass_count']for z in res.values());gate=all(z['reference_graph_pass_count']==z['actual_fixed_plane_count'] and z['reference_area_pass_count']/z['actual_fixed_plane_count']>=.8 for z in res.values())and total>=48
    dump(D/'qualification.json',{'scope':'Fixed actual original source known surface/planes, independent direct triangle source reference scalar qualification, no A/B geometry section candidate.','sources':res,'actual_reference_area_qualified_count':total,'actual_all_source_pass':bool(gate),'actual_A_or_B_runs':0})
    print('actual all source gates',gate,total,flush=True)
if __name__=='__main__':main()
