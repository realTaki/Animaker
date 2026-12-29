"""Independent frozen observed donor-only W/pose/gate check. No held source labels or candidate."""
from pathlib import Path
import os,json,subprocess,numpy as np
from native_profiles import SOURCES,rings,sha,dump
from skin_ops import raw_map,chart_geometry,selected_weights,hair_set,pose_world,POSES
D=Path(__file__).parent;R=Path(os.environ['ANIMAKE_NATIVE_SOURCE_ROOT'])
def explicit(P,W,joints,ibm,world):
    p=P.reshape(-1,3);v=W.reshape(-1,len(joints));o=np.zeros_like(p)
    for i,j in enumerate(joints):
        if np.max(v[:,i])==0:continue
        A=world[int(j)]@ibm[i];o+=v[:,i,None]*(p@A[:3,:3].T+A[:3,3])
    return o.reshape(P.shape)
def main():
 subprocess.run(['sha256sum','-c','donor-freeze.sha256'],cwd=D,check=True)
 q=json.loads((D/'donor-qualification.json').read_text());out={};checks=0;maxerr=0.
 for n in SOURCES:
    rows,meta,data=rings(R,n);m=data['m'];refs,surf=raw_map(data);hset=hair_set(m);lookup={r['owner']:r for r in rows};cnt=0
    for z in q['sources'][n]['rows']:
        g=chart_geometry(data,lookup[z['owner']],refs,surf);p=D/'private'/f'{n}-{z["owner"]}-observed.npz';assert sha(p)==z['private_observed_donor_sha256'];v=np.load(p);assert np.array_equal(v['physical'],g['physical'][g['donor_rows']])
        # Independent actual decoded donor re-read only on preselected24 points, no other rows.
        ww,err,nraw=selected_weights(data,g,v['physical'],surf);assert np.array_equal(ww,v['observed_W'])and err==z['actual_donor_duplicate_max_W_L1']and nraw==z['observed_actual_raw_vertex_rows_decoded'];checks+=4
        W=v['observed_W'];L1=np.array([max(np.sum(abs(w[i]-w[j]))for i in range(4)for j in range(4))for w in W]);assert np.allclose(L1,z['actual_donor_cross_rail_max_pair_L1_per_station'],rtol=0,atol=1e-12)
        lv=float(sum(np.sum(abs(a-b))for a,b in zip(W.mean(1)[:-1],W.mean(1)[1:])));assert abs(lv-z['actual_donor_longitudinal_section_mean_L1'])<1e-12;checks+=2
        mass=W.mean((0,1));possible=sorted([(float(mass[i]),int(j))for i,j in enumerate(g['joints'])if int(j)in hset],key=lambda k:(-k[0],k[1]));mass0=possible[0][0];j=possible[0][1];assert mass0==z['actual_observed_selected_Hair_joint_mean_mass'];checks+=1
        P=g['native_local_P'][g['donor_rows']];base=explicit(P,W,g['joints'],g['ibm'],m.world())
        for (tag,ax,deg),p in zip(POSES,z['actual_native_diagnostic_donor_motion']):
            world,_=pose_world(m,j,ax,deg);a=explicit(P,W,g['joints'],g['ibm'],world);dist=np.linalg.norm(a-base,axis=-1)*1000
            er=max(abs(float(np.sqrt(np.mean(dist**2)))-p['donor_RMS_mm']),abs(float(np.max(dist))-p['donor_max_mm']));maxerr=max(maxerr,er);assert er<1e-9;checks+=2
        if z['qualified']:cnt+=1
        assert not(set(m._cache)&m.forbidden);checks+=1
    assert cnt==q['sources'][n]['qualified_count'];out[n]={'actual_qualified_count':cnt,'held_rows_accessed':0}
 dump(D/'independent-donor.json',{'scope':'Independent actual observed donor-only selected rows reread and explicit weighted posed-point arithmetic, no hidden rows or candidate.','checks':checks,'failures':0,'maximum_donor_motion_arithmetic_delta_mm':maxerr,'sources':out});print('Independent',checks,'max',maxerr)
if __name__=='__main__':main()
