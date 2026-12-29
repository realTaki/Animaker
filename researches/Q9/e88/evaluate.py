"""Independent actual source-native A disjoint runtime and B exported native clip.
Only ordinary character Legs, Torso and Coat pose and physical domains are tested."""
from body_pose import *
from layer_plan import *
from physical_body import dom,proper
from scipy.spatial.transform import Rotation as R
import hashlib,json,time
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def stats(x):
 x=np.asarray(x,float);return {'RMS':float(np.sqrt(np.mean(x*x))),'max':float(x.max())}
def delta(a,b):return np.linalg.norm(a-b,axis=1)*1000
def selected_normals(p):
 d=dom['Legs/0'];T=p.points[d['first']][d['I'][d['selected']]];return np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0])
def cmp_pairs(A,B):
 r={}
 for n in sorted(set(A)|set(B)):
    a=set(map(tuple,A.get(n,[])));b=set(map(tuple,B.get(n,[])));r[n]={'A':len(a),'B':len(b),'novel':len(b-a),'lost':len(a-b)}
 return r
tic=time.monotonic();bld=json.loads((D/'build-receipt.json').read_text());assert sha(S)==bld['source_sha256'] and sha(D/'private-portable.glb')==bld['candidate_sha256']
g=PosedGLB(S);b=PosedGLB(D/'private-portable.glb');lo,up=source_mask(g);P,U=g.clip_length(LOW),g.clip_length(UP);rr=held(P,U)
N={v.get('name'):i for i,v in enumerate(g.nodes)};pelvis=N['pelvis'];rows=[];ids=[];stock={a:{k:[]for k in BODY}for a in 'AB'}
stock_indices={};p0=body_parts_from_moved(g,compose(g,0.))
for n in BODY:
  nv=len(p0[n].points);stock_indices[n]=np.arange(nv)if n=='Legs/0'else np.unique(np.linspace(0,nv-1,64,dtype=int))
for spec in rr:
    tm=spec['time'];u=compose(g,tm);v=b._at_time(NEW,tm);assert u.keys()==v.keys()
    a=body_parts_from_moved(g,u);z=body_parts_from_moved(b,v)
    wa=g.world(moved=u);wb=b.world(moved=v);rigid=wb[pelvis]@np.linalg.inv(wa[pelvis])
    local_rot=max(float((R.from_quat(u[k])*R.from_quat(v[k]).inv()).magnitude()*180/np.pi)for k in lo if k[1]=='rotation')
    local_trans=max(float(np.linalg.norm(u[k]-v[k])*1000)for k in lo if k[1]=='translation')
    upper_max=max(float(abs(u[k]-v[k]).max())for k in up)
    allp=[];owners={};rigid_protected=[]
    for n in BODY:
        assert np.array_equal(a[n].triangles,z[n].triangles)
        e=delta(a[n].points,z[n].points);allp.append(e);owners[n]=stats(e)
        mask=~dom[n]['affected']if n in dom else np.ones(len(e),bool)
        mapped=a[n].points[mask]@rigid[:3,:3].T+rigid[:3,3]
        if len(mapped):rigid_protected.append(float(delta(mapped,z[n].points[mask]).max()))
        for label,p in [('A',a),('B',z)]:stock[label][n].append(p[n].points[stock_indices[n]].astype('<f4'))
    na=selected_normals(a['Legs/0']);nb=selected_normals(z['Legs/0']);ar=np.linalg.norm(na,axis=1);br=np.linalg.norm(nb,axis=1);ok=ar>1e-12
    pa,da=proper(a)
    same=all(np.array_equal(a[n].points,z[n].points)and np.array_equal(a[n].triangles,z[n].triangles)for n in BODY)
    if same:pb,db=pa,da # exact same actual world arrays and original indices, no approximation
    else:pb,db=proper(z)
    contact=cmp_pairs(pa,pb)
    row={**spec,'source_combined_A_lower_rotation_max_error_deg':local_rot,'source_combined_A_lower_pelvis_translation_mm':local_trans,'actual_upper_local_channel_max_component_error':upper_max,
        'actual_ordinary_body_all_raw_world_mm':stats(np.concatenate(allp)),'actual_body_owner_world_mm':owners,'actual_common_pelvis_protected_body_max_mm':max(rigid_protected),
        'actual_leg_selected_small_A_inherited':int((~ok).sum()),'actual_leg_selected_new_small_B':int((ok&(br<=1e-12)).sum()),'actual_leg_area_ratio_min':float((br[ok]/ar[ok]).min()),
        'actual_leg_selected_nonpositive_facet_dot':int((np.sum(na[ok]*nb[ok],axis=1)<=0).sum()),'exact_body_world_and_indices_identical_reuse_proof':same,
        'actual_ordinary_body_exact_proper':contact,'actual_A_physical_support':da,'actual_B_physical_support':db}
    rows.append(row);ids.append({'label':spec['label'],'A':{k:v.tolist()for k,v in pa.items()},'B':{k:v.tolist()for k,v in pb.items()}})
    (D/'partial-held-rows.json').write_text(json.dumps(rows,indent=2)+'\n')
    print(spec['label'],row['actual_ordinary_body_all_raw_world_mm'],same,contact,'elapsed',time.monotonic()-tic,flush=True)
    if time.monotonic()-tic>230:raise RuntimeError('actual physical evaluation cap exceeded')
out={'scope':'A actual source native runtime disjoint mask (10 source Run_Loop repeated lower at original rate, 43 actual source Run_Guard once), B appended same engineered portable standard native clip. Original full source immutable. Actual pose and strict physical test restricted to ordinary body/clothing Legs/Torso/Coat. No other owner-specific evaluation, no original authored complete composite, no global blending/ideal motion/production claim.',
'held_rows':rows,'actual_max_world_ordinary_body_mm':max(r['actual_ordinary_body_all_raw_world_mm']['max']for r in rows),'actual_max_ordinary_body_RMS_mm':max(r['actual_ordinary_body_all_raw_world_mm']['RMS']for r in rows),'physical_A_occurrences':sum(x['A']for r in rows for x in r['actual_ordinary_body_exact_proper'].values()),'physical_B_occurrences':sum(x['B']for r in rows for x in r['actual_ordinary_body_exact_proper'].values()),'physical_novel':sum(x['novel']for r in rows for x in r['actual_ordinary_body_exact_proper'].values()),'physical_lost':sum(x['lost']for r in rows for x in r['actual_ordinary_body_exact_proper'].values()),'literal_identical_world_and_indices_reuse_states':sum(r['exact_body_world_and_indices_identical_reuse_proof']for r in rows),
'gates_pre_stock':{
'G1_exact_native_original_custody_and_disjoint_channels':bld['source_original_document_exact_except_appended_native_clip_accessors_views']and bld['source_original_BIN_prefix_exact']and bld['source_original_animations_exact']==29 and bld['upper_native_channels_and_samplers_exact_original_refs']==43 and len(bld['lower_native_channels'])==10 and all(r['source_exact_repeat_values_bitwise']for r in bld['lower_native_channels'])and bld['lower_native_shared_input_count']==133,
'G2_native_combined_source_local_and_body_world_parity':all(r['source_combined_A_lower_rotation_max_error_deg']<=.01 and r['source_combined_A_lower_pelvis_translation_mm']<=.005 and r['actual_upper_local_channel_max_component_error']<=1e-12 and r['actual_ordinary_body_all_raw_world_mm']['max']<=.01 for r in rows),
'G3_ordinary_body_common_pelvis_and_selected_facet_nonregression':all(r['actual_common_pelvis_protected_body_max_mm']<=1e-6 and r['actual_leg_selected_new_small_B']==0 and r['actual_leg_area_ratio_min']>=.95 and r['actual_leg_selected_nonpositive_facet_dot']==0 for r in rows),
'G4_exact_ordinary_body_and_clothing_proper_pair_identity':all(v['A']==v['B']and v['novel']==v['lost']==0 for r in rows for v in r['actual_ordinary_body_exact_proper'].values())},'elapsed_s':time.monotonic()-tic}
(D/'evaluation.json').write_text(json.dumps(out,indent=2)+'\n');(D/'private-held-contact-ids.json').write_text(json.dumps(ids,separators=(',',':'))+'\n');(D/'stock-roster.json').write_text(json.dumps(rr,indent=2)+'\n')
np.savez_compressed(D/'private-stock-expect.npz',**{a+'_'+n.split('/')[0]:np.asarray(v)for a,dd in stock.items()for n,v in dd.items()},**{'index_'+n.split('/')[0]:ix for n,ix in stock_indices.items()})
print(json.dumps({k:v for k,v in out.items()if k!='held_rows'},indent=2))
