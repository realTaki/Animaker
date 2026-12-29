"""Independent native pose readback of exact frozen A/B. Engineered wrist goal, not
target author ground truth. Same native full scene physical triangle IDs."""
from retarget import *
from physical import dom,proper as exact_contacts
from scipy.spatial.transform import Rotation as R
s=Role(S,True);q=Role(T,False);g={a:PosedGLB(D/f'private-{a}.glb')for a in 'AB'};br=json.loads((D/'build-receipt.json').read_text())
assert all(SHA(D/f'private-{a}.glb')==br['arms'][a]['candidate_sha256']for a in 'AB')
keys=s.g.clip_keys(SRC_CLIP);duration=s.g.clip_length(SRC_CLIP);roster=held_roster(keys,duration);assert all(r['time']not in keys for r in roster)
aids={n for k in q.arm for n in q.arm[k]};desc=set(aids);queue=list(aids)
while queue:
    n=queue.pop()
    for j in q.g.nodes[n].get('children',[]):
        if j not in desc:desc.add(j);queue.append(j)
def parts(m,t,cl=NEW_CLIP):return {p.name:p for p in m.parts(clip=cl,time=t)}
def stats(x):
    x=np.asarray(x,float);return {'RMS':float(np.sqrt(np.mean(x*x))),'mean':float(x.mean()),'max':float(x.max())}
def motion(arm,tm,cs):
    u=g[arm]._at_time(NEW_CLIP,tm);v=g[arm].world(moved=u);r={}
    for k in 'lr':
        c=cs[k];a,e,h=[v[i][:3,3]for i in q.arm[k]]
        w=proper(v[q.arm[k][-1]])
        axis=unit(h-a);pl=unit(e-a-axis*((e-a)@axis));n=unit(np.cross(pl,axis))
        r[k]={'wrist_mm':float(np.linalg.norm(h-c['goal'])*1000),'wrist_global_xyz_mm':(h*1000).tolist(),'engineered_goal_xyz_mm':(c['goal']*1000).tolist(),'shoulder_mm':float(np.linalg.norm(a-c['S'])*1000),'wrist_orientation_degree':float(R.from_matrix(w.T@c['handworld']).magnitude()*180/np.pi),'elbow_plane_degree':float(np.arccos(np.clip(n@c['normal'],-1,1))*180/np.pi),'target_native_segment_length_max_error_mm':float(max(abs(np.linalg.norm(e-a)-c['L'][0]),abs(np.linalg.norm(h-e)-c['L'][1]))*1000)}
    return r,u,v
def compare_pairs(baseline,p):
    out={}
    for n in sorted(set(baseline)|set(p)):
        t=set(map(tuple,baseline.get(n,[])));z=set(map(tuple,p.get(n,[])))
        out[n]={'comparison':len(t),'candidate':len(z),'novel':len(z-t),'lost':len(t-z)}
    return out
def sums(x):return {k:sum(r[k]for r in x.values())for k in ['comparison','candidate','novel','lost']}
def norm2(p,n):
    d=dom[n];v=p.points[d['first']][d['I'][d['selected']]];return np.linalg.norm(np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]),axis=1)
tic=time.monotonic();keyaudit={a:[]for a in 'AB'}
for tm in keys:
    cs=task(s,q,float(tm))
    for a in 'AB':
        r,_,_=motion(a,float(tm),cs);keyaudit[a]+=list(r.values())
keyout={a:{k:stats([r[k]for r in rr])for k in ['wrist_mm','wrist_orientation_degree','elbow_plane_degree','shoulder_mm','target_native_segment_length_max_error_mm']}for a,rr in keyaudit.items()}
rows=[];ids=[];stock={a:{k:[]for k in dom}for a in ['T','A','B']}
for rr in roster:
    tm=rr['time'];ph=rr['source_input_phase'];tt=ph*q.g.clip_length(TARGET_CONTEXT);cs=task(s,q,tm)
    local=q.g._at_time(TARGET_CONTEXT,tt);world=q.g.world(moved=local);base=parts(q.g,tt,TARGET_CONTEXT);cb,base_diag=exact_contacts(base)
    row={**rr,'actual_target_original_context_contact':sum(map(len,cb.values())),'arm':{}}
    allpose={'T':base};cross={}
    for a in 'AB':
        arm,u,v=motion(a,tm,cs);aa=parts(g[a],tm);assert list(aa)==list(base)and len(aa)==75;allpose[a]=aa
        protected=[];shape={};morph_err=max(float(abs(u[k]-x).max())for k,x in local.items())
        nonarm_nodes=max(float(np.abs(v[i]-world[i]).max())for i in world if i not in desc)
        for n,p in aa.items():
            assert np.array_equal(p.triangles,base[n].triangles)
            de=np.linalg.norm(p.points-base[n].points,axis=1)*1000
            if n in dom:
                mask=dom[n]['affected'];protected.append(float(de[~mask].max())if (~mask).any()else 0.)
                i,j=norm2(base[n],n),norm2(p,n);sal=i>1e-12
                shape[n]={'inherited_small_facets':int((~sal).sum()),'new_small_facets':int((sal&(j<=1e-12)).sum()),'area_ratio_min':float((j[sal]/i[sal]).min())if sal.any()else None,'area_ratio_p05':float(np.quantile(j[sal]/i[sal],.05))if sal.any()else None}
            else:protected.append(float(de.max()))
        ca,diag=exact_contacts(aa);cross[a]=ca
        sourcepairs=compare_pairs(cb,ca)
        row['arm'][a]={'wrist':arm,'protected_nonarm_world_max_mm':max(protected),'native_target_context_local_max':morph_err,'native_unaffected_node_world_max_matrix_delta':nonarm_nodes,'new_selected_area':shape,'actual_pair_count':sum(map(len,ca.values())),'novel_vs_original_step_context':sums(sourcepairs),'owner_pairs_vs_original_step_context':sourcepairs,'physical_support':diag}
    bp=compare_pairs(cross['A'],cross['B']);row['B_vs_A_actual_contacts']=sums(bp);row['B_vs_A_owner_pairs']=bp
    ids.append({'label':rr['label'],'actual_original_target_context':{k:v.tolist()for k,v in cb.items()},'A':{k:v.tolist()for k,v in cross['A'].items()},'B':{k:v.tolist()for k,v in cross['B'].items()}})
    for a,pp in allpose.items():
        for k in dom:stock[a][k].append(np.ascontiguousarray(pp[k].points,'<f4'))
    rows.append(row)
    (D/'partial-held-rows.json').write_text(json.dumps(rows,indent=2)+'\n')
    print(rr['label'],[(a,[x['wrist_mm']for x in row['arm'][a]['wrist'].values()],row['arm'][a]['actual_pair_count'])for a in 'AB'],row['B_vs_A_actual_contacts'],time.monotonic()-tic,flush=True)
    if time.monotonic()-tic>175:raise RuntimeError('prospective evaluator cap exceeded')
arms={}
for a in 'AB':
    rr=[x['arm'][a]for x in rows];wr=[v for r in rr for v in r['wrist'].values()]
    sums0={k:sum(x['novel_vs_original_step_context'][k]for x in rr)for k in ['comparison','candidate','novel','lost']}
    arms[a]={'held_wrist_error_mm':stats([x['wrist_mm']for x in wr]),'held_native_wrist_orientation_error_deg':stats([x['wrist_orientation_degree']for x in wr]),'held_elbow_plane_error_deg':stats([x['elbow_plane_degree']for x in wr]),'held_shoulder_error_mm':stats([x['shoulder_mm']for x in wr]),'held_native_segment_length_error_mm':stats([x['target_native_segment_length_max_error_mm']for x in wr]),'source_key_task_audit':keyout[a],'physical_pairs_vs_original_nonarm_Step_descriptive':sums0,
    'gates_pre_stock':{
    'G1_exact_native_custody_and_protected_context':br['arms'][a]['original_prefix_exact']and br['arms'][a]['original_document_unchanged_except_added_animation_accessors_views']and br['arms'][a]['original_native_clips']==4 and br['arms'][a]['unchanged_target_context_output_refs']and all(r['protected_nonarm_world_max_mm']<=.005 and r['native_target_context_local_max']<=1e-6 and r['native_unaffected_node_world_max_matrix_delta']<=1e-6 for r in rr),
    'G2_engineered_target_wrist_reach':stats([x['wrist_mm']for x in wr])['RMS']<=.30 and max(x['wrist_mm']for x in wr)<=2 and keyout[a]['wrist_mm']['max']<=.01,
    'G3_actual_wrist_orientation_and_pose_anchors':max(x['wrist_orientation_degree']for x in wr)<=1 and max(x['elbow_plane_degree']for x in wr)<=5 and max(x['shoulder_mm']for x in wr)<=.005 and max(x['target_native_segment_length_max_error_mm']for x in wr)<=.005,
    'G4_actual_source_context_shape_nonregression':all(v['new_small_facets']==0 and v['area_ratio_min']>=.25 for r in rr for v in r['new_selected_area'].values()),
    'G5_no_new_proper_crossing_vs_actual_unchanged_target_Step_context':all(r['novel_vs_original_step_context']['novel']==0 for r in rr)
    }}
A,B=arms['A']['held_wrist_error_mm']['RMS'],arms['B']['held_wrist_error_mm']['RMS'];cmp={'C1_held_wrist_error_gain_ge_70pct_and_5mm':B<=A*.3 and A-B>=5,'C2_no_B_novel_proper_pairs_vs_actual_A_and_count_nonincrease':all(r['B_vs_A_actual_contacts']['novel']==0 and r['B_vs_A_actual_contacts']['candidate']<=r['B_vs_A_actual_contacts']['comparison']for r in rows)}
out={'scope':'Actual normalized source wrist engineered target and native same target context; original target Step is descriptive different pose, G5 conservative no-new-context contact engineering safety gate, not same-task ground truth. C2 exact same-task A physical comparison. No target author desired motion, physical touch, or ideal motion claim.','arms':arms,'comparative':cmp,'rows':rows,'elapsed_s':time.monotonic()-tic}
(D/'evaluation.json').write_text(json.dumps(out,indent=2)+'\n');(D/'private-held-pair-ids.json').write_text(json.dumps(ids,separators=(',',':'))+'\n');(D/'stock-roster.json').write_text(json.dumps(roster,indent=2)+'\n')
np.savez_compressed(D/'private-stock-expected.npz',**{a+'_'+k.split('/')[0]:np.asarray(v)for a,dd in stock.items()for k,v in dd.items()})
print(json.dumps({'arms':arms,'comparative':cmp,'elapsed_s':out['elapsed_s']},indent=2))
