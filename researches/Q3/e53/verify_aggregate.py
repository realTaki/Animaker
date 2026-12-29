"""Independent actual source readback and aggregate verification, no interpolation/candidate regeneration."""
import os,subprocess,json
from pathlib import Path
import numpy as np
from source_chart import SOURCES,rings,sha,dump
D=Path(__file__).parent;ROOT=Path(os.environ['ANIMAKE_NATIVE_SOURCE_ROOT'])
def main():
    subprocess.run(['sha256sum','-c','candidate-freeze.sha256'],cwd=D,check=True)
    q=json.loads((D/'qualification.json').read_text());ans=json.loads((D/'result.json').read_text())
    errs={a:[]for a in 'AB'};scope=0;mx=0.;checks=0;truthread=0
    def eq(x,y,eps=1e-10):
        nonlocal mx,checks
        e=abs(float(x)-float(y));mx=max(e,mx);assert e<=eps,(x,y,e);checks+=1
    for n,s in q['sources'].items():
        rr,meta,d=rings(ROOT,n);rs={x['owner']:x for x in rr}
        for z in s['selected']:
            id=z['owner'];r=rs[id];p=d['world_unique'][r['physical_index']]
            # Explicit independent source centroid pair-sum; float roundoff tolerated.
            T=(p[:,0]+p[:,1]+p[:,2]+p[:,3])*.25
            f=np.load(D/'private'/f'{n}-{id}-observed.npz');ids=f['observed_ids'];H=np.array([i for i in range(len(T))if i not in set(ids.tolist())]);assert np.max(np.abs(T[ids]-f['observed_C']))<1e-12
            truthread+=len(T);scope+=len(H);out=next(x for x in ans['sources'][n]['rows']if x['owner']==id)
            for arm in 'AB':
                a=np.load(D/'private'/f'{arm}-{n}-{id}-predict.npz')['pred']
                for i,P in enumerate(a):
                    row=out[arm][i];e=1000*np.sqrt(np.einsum('ij,ij->i',P[H]-T[H],P[H]-T[H]));errs[arm].extend(e.tolist())
                    eq(np.linalg.norm(e)/np.sqrt(len(e)),row['held_RMS_mm']);eq(np.percentile(e,95),row['held_p95_mm']);eq(max(e),row['held_max_mm']);eq(np.mean(e),row['held_MAE_mm'])
                    equiv=1000*np.sqrt(np.einsum('ij,ij->i',P[H]-a[0,H],P[H]-a[0,H]));eq(np.linalg.norm(equiv)/np.sqrt(len(equiv)),row['equivariance_RMS_mm']);eq(max(equiv),row['equivariance_max_mm'])
                    lens=lambda z:sum(np.sqrt(np.sum(np.diff(z,axis=0)**2,axis=1)));eq(100*abs(lens(P)/lens(T)-1),row['arc_relative_abs_error_pct'])
                    ac=[];zero=0
                    for j in H:
                        x=T[j+1]-T[j-1];y=P[j+1]-P[j-1];u=np.linalg.norm(x);v=np.linalg.norm(y)
                        if u<=1e-10:continue
                        if v<=1e-10:zero+=1;ac.append(180);continue
                        # Independent atan2 cross/dot angular computation, not acos.
                        ac.append(float(np.degrees(np.arctan2(np.linalg.norm(np.cross(x,y)),np.dot(x,y)))))
                    eq(len(ac),row['truth_defined_tangent_count']);eq(zero,row['predicted_zero_tangent_count']);eq(np.mean(ac),row['held_tangent_mean_deg'],eps=1e-8)
                    excess=[];rad=[]
                    for j,k in zip(ids[:-1],ids[1:]):
                        x=T[k]-T[j];u=x/np.linalg.norm(x);s0=(T[j:k+1]-T[j])@u;s1=(P[j:k+1]-T[j])@u
                        excess.append(max(0,np.max(s1)-np.max(s0),np.min(s0)-np.min(s1))*1000)
                        r0=np.linalg.norm(np.cross(T[j:k+1]-T[j],u),axis=1);r1=np.linalg.norm(np.cross(P[j:k+1]-T[j],u),axis=1);rad.append(max(0,np.max(r1)-np.max(r0))*1000)
                    eq(max(excess),row['chord_longitudinal_excess_mm']);eq(max(rad),row['chord_radial_excess_mm'])
    for arm in 'AB':
        assert len(errs[arm])==scope*4;eq(np.percentile(errs[arm],95),ans['aggregates'][arm]['pooled_all_frame_p95_mm'])
    dump(D/'independent-readback.json',{'scope':'Actual original source explicit independent centroid arithmetic and held scalar/geometry checks on both already frozen predictions, independent atan2 tangent and cross-product chord radial; no regeneration.','original_native_centroids_read_back':truthread,'actual_held_unique_centroids':scope,'actual_held_error_occurrences_per_arm':scope*4,'numeric_reconciliations':checks,'maximum_numeric_difference':mx,'actual_candidate_fit_reruns':0})
if __name__=='__main__':main()
