"""Only actual frozen observed native donor weights and probe original native rig motion; no held data."""
import os,hashlib,json,time,subprocess
from pathlib import Path
import numpy as np
from native_profiles import SOURCES,rings,dump,sha
from skin_ops import raw_map,chart_geometry,selected_weights,hair_set,POSES,pose_world,LBS
D=Path(__file__).parent;R=Path(os.environ['ANIMAKE_NATIVE_SOURCE_ROOT'])
def arsha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def main():
 subprocess.run(['sha256sum','-c','geometry-freeze.sha256'],cwd=D,check=True)
 q=json.loads((D/'geometry-qualification.json').read_text());assert q['all_geometry_pass'];out={}
 for n in SOURCES:
    t=time.process_time();rows,meta,data=rings(R,n);refs,surf=raw_map(data);m=data['m'];source_rows={r['owner']:r for r in rows};path=D/'private'/f'{n}-geometry-roster.json';assert sha(path)==q['sources'][n]['geometry_roster_sha256'];reg=json.loads(path.read_text())['selected'];hset=hair_set(m);res=[]
    for a in reg:
        r=source_rows[a['owner']];g=chart_geometry(data,r,refs,surf);assert arsha(g['physical'])==a['physical_ring_sha256'] and g['donor_rows'].tolist()==a['donor_rows'] and arsha(g['native_local_P'])==a['local_raw_chart_position_sha256'] and arsha(g['chart_F'])==a['chart_native_faces_sha256'] and arsha(g['joints'])==a['native_joint_palette_sha256']
        dr=g['donor_rows'];obsids=g['physical'][dr];W,err,reads=selected_weights(data,g,obsids,surf)
        assert W.shape[:2]==(6,4) and np.allclose(W.sum(2),1,rtol=0,atol=1e-12)
        pair=np.max(np.sum(abs(W[:,:,None,:]-W[:,None,:,:]),axis=-1),axis=(1,2));long=float(np.sum(abs(np.diff(np.mean(W,axis=1),axis=0))))
        mass=W.mean(axis=(0,1));cands=[(float(mass[i]),int(j))for i,j in enumerate(g['joints'])if int(j)in hset];cands.sort(key=lambda v:(-v[0],v[1]));j=cands[0][1]if cands else None;mass0=cands[0][0]if cands else 0.
        motion=[];neutral=LBS(g['native_local_P'][dr],W,g['joints'],g['ibm'],m.world());neuerr=float(np.max(np.linalg.norm(neutral-g['neutral_common_P'][dr],axis=2))*1000)
        if j is not None and m.nodes[j].get('name')and sum(x.get('name')==m.nodes[j].get('name')for x in m.nodes)==1:
            for tag,ax,deg in POSES:
                world,turn=pose_world(m,j,ax,deg);p=LBS(g['native_local_P'][dr],W,g['joints'],g['ibm'],world);dist=np.linalg.norm(p-neutral,axis=-1)*1000;motion.append({'pose':tag,'donor_RMS_mm':float(np.sqrt(np.mean(dist**2))),'donor_max_mm':float(dist.max())})
        gate=[err<=1e-6, int(np.sum(pair>=.10))>=2 and long>=.20,j is not None and mass0>=.10 and len(motion)==2, bool(len(motion)==2 and max(x['donor_RMS_mm']for x in motion)>=1. and min(x['donor_max_mm']for x in motion)>=3.),neuerr<=.001]
        z={'owner':r['owner'],'actual_T':r['T'],'actual_rows':r['rings'],'arc_mm':r['arc_m']*1000,'native_skin_joint_count':len(g['joints']),'actual_observed_positive_joint_count':int(np.sum(mass>1e-7)),'observed_donor_physical_points':24,'observed_actual_raw_vertex_rows_decoded':reads,'held_point_count':(r['rings']-6)*4,'actual_donor_duplicate_max_W_L1':err,'actual_donor_cross_rail_max_pair_L1_per_station':pair.tolist(),'actual_donor_longitudinal_section_mean_L1':long,'actual_observed_selected_Hair_joint_mean_mass':mass0,'neutral_source_donor_LBS_common_bind_max_mm':neuerr,'actual_native_diagnostic_donor_motion':motion,'qualification_gates':gate,'qualified':all(gate)}
        dep=D/'private'/f'{n}-{r["owner"]}-observed.npz';np.savez_compressed(dep,physical=obsids,donor_rows=dr,observed_W=W,joints=g['joints'])
        z['private_observed_donor_sha256']=sha(dep)
        if z['qualified']:
            p=D/'private'/f'{n}-{r["owner"]}-common.npz';np.savez_compressed(p,t=g['t'],physical=g['physical'],native_local_P=g['native_local_P'],native_neutral_P=g['neutral_common_P'],chart_F=g['chart_F'],donor_rows=dr,donor_W=W,joints=g['joints'],ibm=g['ibm'],diagnostic_joint=np.array(j),skin_index=np.array(g['skin_index']))
            z['private_common_sha256']=sha(p)
        res.append(z);print(n,z,flush=True)
    assert not(set(m._cache)&m.forbidden);found=sum(x['qualified']for x in res)
    out[n]={'source_sha256':SOURCES[n][1],'source_preselected':len(res),'qualified_count':found,'source_qual_pass':found>=3,'rows':res,'actual_donor_read_CPU_seconds':time.process_time()-t,'actual_held_author_W_reads':0,'actual_full_W_accessor_reads':0}
 dump(D/'donor-qualification.json',{'scope':'Actual fixed observed source donor W rows and actual native-joint diagnostics only; no held native W/P accessed, no candidates.','sources':out,'all_sources_pass':all(x['source_qual_pass']for x in out.values())})
if __name__=='__main__':main()
