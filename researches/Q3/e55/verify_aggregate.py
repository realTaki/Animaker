"""Independent actual source-edge and original scalar readback of frozen outputs, no hull/stitch candidate rerun."""
from pathlib import Path
import hashlib,json,subprocess
import numpy as np
from scipy.spatial import cKDTree
D=Path(__file__).parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,d):Path(p).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def main():
    subprocess.run(['sha256sum','-c','candidate-freeze.sha256'],cwd=D,check=True)
    q=json.loads((D/'qualification.json').read_text());r=json.loads((D/'result.json').read_text());cand={a:json.loads((D/f'candidate-{a}.json').read_text())for a in 'AB'};lookup={a:{(z['source'],z['owner'],z['plane_index']):z for z in cand[a]['rows']}for a in 'AB'}
    checks=0;maxerr=0.;edge_count=0;maxedge=0.;actual_planes=0
    def eq(x,y,tol=1e-9):
        nonlocal checks,maxerr
        e=abs(float(x)-float(y));maxerr=max(maxerr,e);assert e<=tol,(x,y,e);checks+=1
    for name,s in q['sources'].items():
        for o in s['owners']:
            p=D/'private'/f'{name}-{o["owner"]}-source.npz';assert sha(p)==o['private_source_input_sha256'];z=np.load(p);Q=z['Q'];F=z['F']
            edges=np.unique(np.sort(np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]),axis=1),axis=0)
            for j,plane in enumerate(z['planes']):
                actual_planes+=1;ref=o['fixed_planes'][j];d=Q[:,2]-plane;ok=d[edges[:,0]]*d[edges[:,1]]<0;E=edges[ok];a0=Q[E[:,0]];b0=Q[E[:,1]]
                # Direct signed-distance intercept of each independent original actual edge, no loop-stitch.
                da=abs(d[E[:,0]]);db=abs(d[E[:,1]]);orig=(a0*db[:,None]+b0*da[:,None])/(da+db)[:,None]
                for arm in 'AB':
                    a=lookup[arm][(name,o['owner'],j)];p=D/'private'/f'{arm}-{name}-{o["owner"]}-{j}-measurement.npz';assert sha(p)==a['private_result_sha256'];v=np.load(p);xy=v['xy'];off=v['offsets'];assert len(off)==2 and off[0]==0 and off[-1]==len(xy)  # actual all single loops
                    if arm=='A':
                        ids=v['selected_vertices'];assert np.array_equal(ids,np.lexsort((np.arange(len(Q)),np.abs(d)))[:12]);dist,_=cKDTree(Q[ids,:2]).query(xy,k=1);assert float(dist.max())<=1e-12
                        eq(np.max(abs(d[ids])),a['adaptive_slab_half_width_mm'])
                    else:
                        dist,idx=cKDTree(orig[:,:2]).query(xy,k=1);assert len(set(idx.tolist()))==len(xy)==len(orig);edge_count+=len(orig);maxedge=max(maxedge,float(dist.max()));assert maxedge<=1e-9;eq(len(orig),a['actual_physical_crossing_edge_nodes'])
                    # Independent scalar readback from already stored actual measured polygon, no hull/stitch.
                    P=xy-xy.mean(0);T=np.roll(P,-1,axis=0);area=.5*abs(float(np.sum(P[:,0]*T[:,1]-P[:,1]*T[:,0])));peri=sum(np.hypot(*(P-T).T));w=np.max(xy,axis=0)-np.min(xy,axis=0)
                    eq(w[0],a['width_x_mm']);eq(w[1],a['width_y_mm']);eq(peri,a['raw_path_perimeter_mm']);eq(area,a['parity_area_mm2'])
                    if arm=='B':
                        eq(w[0],ref['reference_width_x_mm']);eq(w[1],ref['reference_width_y_mm']);eq(peri,ref['reference_raw_path_perimeter_mm']);eq(area,ref['reference_parity_area_mm2'])
    for arm in 'AB':
        v=[z[arm]for z in r['rows']]
        for k in ('width_axis_relative_MAE','perimeter_relative_abs_error','area_relative_abs_error'):
            eq(np.mean([x[k]for x in v]),r['aggregates'][arm]['all'][k+'_mean'])
    dump(D/'independent-readback.json',{'scope':'Frozen A selected vertices/hull vertex membership, frozen B one-to-one matches independent direct original actual crossing-edge intercepts, direct saved single-loop scalar readback and scalar aggregation; no candidate regeneration.','actual_source_planes':actual_planes,'actual_original_crossing_edges_read_back':edge_count,'max_exact_B_original_edge_coordinate_residual_mm':maxedge,'numeric_reconciliations':checks,'maximum_numeric_scalar_difference':maxerr,'actual_candidate_regeneration':0})
if __name__=='__main__':main()
