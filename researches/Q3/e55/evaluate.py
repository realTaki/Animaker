"""Compare scalar original source plane reference and frozen A/B measurements, no rerun."""
from pathlib import Path
import subprocess,json,numpy as np
D=Path(__file__).parent
def dump(p,d):Path(p).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def main():
    subprocess.run(['sha256sum','-c','prospective-lock.sha256'],cwd=D,check=True);subprocess.run(['sha256sum','-c','candidate-freeze.sha256'],cwd=D,check=True)
    q=json.loads((D/'qualification.json').read_text());a={x:json.loads((D/f'candidate-{x}.json').read_text())for x in 'AB'}
    ref=[];am={x:{(z['source'],z['owner'],z['plane_index']):z for z in a[x]['rows']}for x in 'AB'}
    for n,s in q['sources'].items():
        for o in s['owners']:
            for p in o['fixed_planes']:
                ref.append((n,o['owner'],p['plane_index'],p))
    assert len(ref)==56 and all(len(am[x])==56 for x in 'AB')
    res=[]
    for n,o,i,p in ref:
        key=(n,o,i);row={'source':n,'owner':o,'plane_index':i,'original_reference_width_x_mm':p['reference_width_x_mm'],'original_reference_width_y_mm':p['reference_width_y_mm'],'original_reference_raw_path_perimeter_mm':p['reference_raw_path_perimeter_mm'],'original_reference_parity_area_mm2':p['reference_parity_area_mm2'],'original_reference_loop_count':p['reference_loop_count'],'original_reference_holes':p['reference_holes'],'original_reference_crossing_T':p['crossing_T'],'reference_area_qualified':p['reference_area_qualified']}
        for x in ('A','B'):
            z=am[x][key];out={'measurement_qualified':z['source_measurement_qualified'],'measurement_CPU_seconds':z['measurement_CPU_seconds']}
            if x=='A':out.update({k:z[k]for k in ('actual_selected_vertices','adaptive_slab_half_width_mm','slab_half_width_as_axis_fraction')})
            if z['source_measurement_qualified']:
                w=np.array([z['width_x_mm'],z['width_y_mm']]);r=np.array([p['reference_width_x_mm'],p['reference_width_y_mm']]);err=abs(w-r)
                e=abs(z['raw_path_perimeter_mm']-p['reference_raw_path_perimeter_mm']);area=p['reference_parity_area_mm2'];ae=abs(z['parity_area_mm2']-area)if area is not None and z['parity_area_mm2']is not None else None
                out.update({'width_abs_max_mm':float(err.max()),'width_axis_relative_MAE':float(np.mean(err/r)),'perimeter_abs_error_mm':float(e),'perimeter_relative_abs_error':float(e/p['reference_raw_path_perimeter_mm']),'area_abs_error_mm2':float(ae)if ae is not None else None,'area_relative_abs_error':float(ae/area)if ae is not None else None,'loop_count':z['loop_count'],'holes':z['holes'],'actual_width_x_mm':z['width_x_mm'],'actual_width_y_mm':z['width_y_mm'],'actual_raw_path_perimeter_mm':z['raw_path_perimeter_mm'],'actual_parity_area_mm2':z['parity_area_mm2']})
                if x=='B':out.update({k:z[k]for k in ('actual_crossing_T','actual_physical_crossing_edge_nodes','actual_simple_nonintersecting','actual_max_plane_residual_mm')})
            row[x]=out
        res.append(row)
    def stat(arm,rows):
        y=[z[arm]for z in rows if z[arm]['measurement_qualified']];a={'qualified_count':len(y),'attempted_count':len(rows),'area_qualified_count':sum(z['area_abs_error_mm2']is not None for z in y)}
        for key in ('width_axis_relative_MAE','perimeter_relative_abs_error','area_relative_abs_error'):
            val=[z[key]for z in y if z[key]is not None];a[key+'_mean']=float(np.mean(val))if val else None
        for key in ('width_abs_max_mm','perimeter_abs_error_mm','area_abs_error_mm2'):
            val=[z[key]for z in y if z[key]is not None];a[key+'_max']=float(max(val))if val else None;a[key+'_p95']=float(np.quantile(val,.95))if val else None
        a['measurement_CPU_seconds']=float(sum(z[arm]['measurement_CPU_seconds']for z in rows))
        if arm=='A':
            a['adaptive_slab_half_width_mm_median']=float(np.median([z[arm]['adaptive_slab_half_width_mm']for z in rows]));a['adaptive_slab_half_width_mm_max']=float(max(z[arm]['adaptive_slab_half_width_mm']for z in rows));a['slab_half_width_as_axis_fraction_median']=float(np.median([z[arm]['slab_half_width_as_axis_fraction']for z in rows]));a['slab_half_width_as_axis_fraction_max']=float(max(z[arm]['slab_half_width_as_axis_fraction']for z in rows))
        return a
    ag={x:{'all':stat(x,res),'per_source':{n:stat(x,[z for z in res if z['source']==n])for n in q['sources']}}for x in 'AB'};A=ag['A']['all'];B=ag['B']['all']
    gate={'fixed_actual_source_56_planes_both_measured':len(res)==56 and A['qualified_count']==B['qualified_count']==56,
          'B_actual_loop_hole_and_crossing_lineage_reference_exact':all(z['B']['measurement_qualified']and z['B']['actual_crossing_T']==z['original_reference_crossing_T']and z['B']['loop_count']==z['original_reference_loop_count']and z['B']['holes']==z['original_reference_holes']and z['B']['actual_simple_nonintersecting']and z['B']['actual_max_plane_residual_mm']<=1e-7 for z in res),
          'B_source_axis_width_and_path_perimeter_numeric_agreement':B['qualified_count']==56 and B['width_abs_max_mm_max']<=1e-7 and B['perimeter_abs_error_mm_max']<=1e-6,
          'B_source_qualified_parity_area_numeric_agreement':B['area_qualified_count']==q['actual_reference_area_qualified_count']==56 and B['area_abs_error_mm2_max']<=1e-5,
          'practical_vertex_hull_error_on_each_native_source':all((t['width_axis_relative_MAE_mean']>=.05 or t['area_relative_abs_error_mean']>=.10)for t in ag['A']['per_source'].values()),
          'B_source_measurement_error_noninferior_for_width_path_area':all(B[k]<=A[k] for k in ('width_axis_relative_MAE_mean','perimeter_relative_abs_error_mean','area_relative_abs_error_mean'))}
    dump(D/'result.json',{'scope':'Known original actual native mesh and same fixed PCA source planes; adaptive vertex hull vs exact lineage stitch, independent original direct geometric reference known; only section measurements, no mesh/image/art.','actual_fixed_source_owners':8,'actual_fixed_source_planes':len(res),'aggregates':ag,'gates':{k:bool(v)for k,v in gate.items()},'pass_count':sum(gate.values()),'rows':res})
    print(ag,gate,flush=True)
if __name__=='__main__':main()
