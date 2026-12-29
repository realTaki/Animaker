"""Frozen private actual point / source-contact / geometry-mask independent arithmetic only."""
from pathlib import Path
import json,subprocess,numpy as np
D=Path(__file__).parent
def main():
 subprocess.run(['sha256sum','-c','prediction-freeze.sha256'],cwd=D,check=True)
 r=json.loads((D/'result.json').read_text());p=np.load(D/'private'/'held-native-point-arrays.npz');c=np.load(D/'private'/'actual-raw-strict-pairs.npz');m=np.load(D/'private'/'actual-visible-masks.npz');checks=0;eps=0.
 def checkmetric(x,z):
    nonlocal checks,eps
    v=[x.size,float(np.mean(x)),float(np.sqrt(np.sum(x*x)/x.size)),float(np.percentile(x,95)),float(np.max(x))]
    q=[z[i]for i in ('count','mean','RMS','p95','max')]
    er=max(abs(a-b)for a,b in zip(v,q));eps=max(eps,er);assert er<1e-8;checks+=5
 for chart in r['actual_chart_rows']:
    k=str(chart['native_owner'])
    for arm in 'AB':checkmetric(p[f'{k}_{arm}_W_L1'],chart['arms'][arm]['held_W_L1'])
    for pose in chart['poses']:
        tag=pose['pose'];checkmetric(p[f'{k}_{tag}_true_held_motion'],pose['actual_source_held_motion_mm'])
        base=set(map(tuple,c[f'{k}_{tag}_source'].tolist()));assert len(base)==pose['actual_source_raw_strict_incident_pairs'];checks+=1
        for arm in 'AB':
            est=p[f'{k}_{tag}_{arm}_P'];truth=p[f'{k}_{tag}_true_held_pose'];x=np.linalg.norm(est-truth,axis=-1)*1000
            checkmetric(x,pose['arms'][arm]['held_actual_native_position_error_mm'])
            z=set(map(tuple,c[f'{k}_{tag}_{arm}'].tolist()));rr=pose['arms'][arm];assert [len(z),len(z-base),len(base-z)]==[rr['raw_strict_incident_pairs'],rr['novel_vs_actual_source_raw_pair_ids'],rr['lost_vs_actual_source_raw_pair_ids']];checks+=3
        for i,v in enumerate(pose['views']):
            s=m[f'{k}_{tag}_{i}_source'];assert int(s.sum())==v['actual_native_source_visible_pixels'];checks+=1
            for arm in 'AB':
                q=m[f'{k}_{tag}_{i}_{arm}'];a=int(np.sum(s&q));b=int(np.sum(s|q));z=v['arms'][arm];assert [a,b,int(q.sum())]==[z['intersection'],z['union'],z['actual_visible_pixels']];checks+=3
                if v['qualified']:assert a/b==z['IoU'];checks+=1
 for mode in 'AB':
    A=r['equal_owner_macro'][mode];rr=r['actual_chart_rows']
    w=sum(x['arms'][mode]['held_W_L1']['mean']for x in rr)/len(rr);p0=[z['arms'][mode]['held_actual_native_position_error_mm']['RMS']for x in rr for z in x['poses']];vv=[v['arms'][mode]['IoU']for x in rr for z in x['poses']for v in z['views']if v['qualified']]
    assert abs(w-A['held_W_L1_equal_owner_mean'])<1e-10 and abs(sum(p0)/len(p0)-A['actual_held_P_RMS_equal_pose_owner_mm'])<1e-10
    if vv:assert abs(sum(vv)/len(vv)-A['opaque_visible_IoU_mean'])<1e-10
    assert sum(z['arms'][mode]['novel_vs_actual_source_raw_pair_ids']for x in rr for z in x['poses'])==A['novel_strict_raw_pair_occurrences'];checks+=4
 (D/'independent-aggregate.json').write_text(json.dumps({'checks':checks,'failures':0,'maximum_metric_arithmetic_delta':eps,'scope':'Independent frozen actual point arrays, raw exact contact pairs and visibility counts; no candidate/source label re-estimation.'},indent=2)+'\n');print('Independent',checks,'max scalar',eps)
if __name__=='__main__':main()
