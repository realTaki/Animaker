"""Independently reopen all frozen real .blend files and verify exact semantic results."""
import argparse,os,json,time,hashlib,subprocess
from pathlib import Path
import numpy as np
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def compare(base,new):
 b=base['inventory'];n=new['inventory'];expected=b['expected_one_edit_targets'];mt=[];key_diffs=[];other_morph=[];target={}
 assert set(b['mesh'])==set(n['mesh'])
 for name,a in b['mesh'].items():
  c=n['mesh'][name]
  for k in a:
   if k!='keys' and a[k]!=c[k]:mt.append(name+':'+k)
  if set(a['keys'])!=set(c['keys']):key_diffs.append(name+':names')
  for k,v in a['keys'].items():
   if k not in c['keys']:continue
   h=c['keys'][k];label=name+':'+k
   if label in expected:target[label]={'actual':h['points'],'expected':expected[label],'exact':h['points']==expected[label],'changed':v['points']!=h['points']}
   elif v['points']!=h['points']:other_morph.append(label)
   if {a:b for a,b in v.items()if a!='points'}!={a:b for a,b in h.items()if a!='points'}:key_diffs.append(label+':metadata')
 rig=b['rig'];rr=n['rig'];other_pose=[bone for bone in rig['pose'] if bone!='Head' and rig['pose'][bone]!=rr['pose'][bone]]
 H0=np.asarray(rig['pose']['Head']['basis'],float);H1=np.asarray(rr['pose']['Head']['basis'],float);s0=np.linalg.norm(H0[:3,:3],axis=0);s1=np.linalg.norm(H1[:3,:3],axis=0);rotation_diff=float(np.max(abs(H0[:3,:3]/s0-H1[:3,:3]/s1)));position_diff=float(np.max(abs(H0[:3,3]-H1[:3,3])))
 gates={'base_mesh_and_attributes_exact':not mt,'all_shape_key_names_and_metadata_exact':not key_diffs,'all_nontarget_morphs_exact':not other_morph,'nine_expected_target_arrays_exact_changed':set(target)==set(expected) and len(target)==9 and all(v['exact']and v['changed']for v in target.values()),'bones_rest_exact':rig['rest']==rr['rest'],'other_pose_bases_exact':not other_pose,'head_scale_1p10_only':max(abs(np.array(rr['pose']['Head']['scale'])-1.10))<=1e-6 and rotation_diff<=1e-6 and position_diff<=1e-6,'original_actions_exact':b['actions']==n['actions'] and rig['action']==rr['action'] and rig['track_names']==rr['track_names'],'materials_exact':b['materials']==n['materials'],'images_exact':b['images']==n['images']}
 return {'gates':gates,'mesh_differences':mt,'key_metadata_differences':key_diffs,'other_morph_differences':other_morph,'other_pose_differences':other_pose,'target_arrays':target,'head_pose_scale':rr['pose']['Head']['scale'],'head_rotation_normalized_matrix_max_delta':rotation_diff,'head_local_position_max_delta_m':position_diff}
def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--blender',type=Path,required=True);p.add_argument('--trials',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();root=a.root.resolve();out=a.out.resolve();out.mkdir(exist_ok=False)
 f=read(a.trials/'candidate-freeze.json');tim=read(a.trials/'timing.json');base=read(root/'baseline-snapshot.json');assert sha(root/'baseline.blend')==f['baseline_sha256'];assert sha(a.trials/'timing.json')==f['timing_sha256'];assert sha(root/'protocol.md')==f['protocol_sha256'];assert len(f['files'])==9
 env=os.environ.copy();env.update({'HOME':str(root/'home'),'XDG_CONFIG_HOME':str(root/'home/.config'),'XDG_CACHE_HOME':str(root/'home/.cache'),'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'})
 outcomes=[];first=None;first_eval=None
 for row in tim['rows']:
  name=row['arm']+str(row['repeat']);file=a.trials/name/'final.blend';assert sha(file)==f['files'][name+'/final.blend'];j=out/f'{name}-snapshot.json';cap=''
  if row['repeat']==1:
   cp=out/f'{name}-capture';cp.mkdir();cap=str(cp)
  t=time.perf_counter()
  with (out/f'{name}.log').open('w')as log:
   subprocess.run([str(a.blender),'--background',str(file),'--python-exit-code','19','-P',str(root/'run_snapshot.py'),'--',str(root),str(j),cap],env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=180)
  r=read(j);z=compare(base,r)
  n={k:v for k,v in r['inventory'].items()if k!='expected_one_edit_targets'}
  if first is None:first=n;first_eval=r['evaluated']
  z.update({'name':name,'candidate_sha256':sha(file),'actual_snapshot_sha256':sha(j),'semantic_equals_first':n==first,'evaluated_world_equals_first':r['evaluated']==first_eval,'eval_seconds':time.perf_counter()-t,'actual_mesh_count':len(n['mesh']),'actual_action_count':len(n['actions'])})
  outcomes.append(z);write(out/'partial.json',outcomes);print(name,z['gates'],z['semantic_equals_first'],z['evaluated_world_equals_first'],flush=True)
 speed={}
 for arm in 'ABC':
  rows=[x for x in tim['rows']if x['arm']==arm];speed[arm]={'total_seconds':[x['total_seconds']for x in rows],'median_total_seconds':float(np.median([x['total_seconds']for x in rows])),'peak_rss_bytes':[x['peak_process_tree_rss_bytes']for x in rows],'median_peak_rss_bytes':float(np.median([x['peak_process_tree_rss_bytes']for x in rows]))}
  if arm=='C':speed[arm].update({'startup_seconds':[x['startup_and_handshake_seconds']for x in rows],'warm_edit_response_seconds':[v['external_response_seconds']for x in rows for v in x['stages']],'save_call_seconds':[x['save_call_seconds']for x in rows]})
 if speed['C'].get('warm_edit_response_seconds'):speed['C']['median_warm_edit_response_seconds']=float(np.median(speed['C']['warm_edit_response_seconds']))
 gates={'all_9_expected_semantic_edit_gates':all(all(x['gates'].values())for x in outcomes),'all_final_semantic_equal':all(x['semantic_equals_first']for x in outcomes),'all_actual_evaluated_world_arrays_equal':all(x['evaluated_world_equals_first']for x in outcomes),'persistent_total_at_least_30_percent_faster_than_repeated':speed['C']['median_total_seconds']<=.70*speed['A']['median_total_seconds']}
 result={'scope':'one actual original model, six native edits, three matched workflow repeats; real official local MCP, no external LLM, no GLB conversion','candidate_freeze_sha256':sha(a.trials/'candidate-freeze.json'),'baseline_snapshot_sha256':sha(root/'baseline-snapshot.json'),'outcomes':outcomes,'timings':speed,'gates':gates,'semantic_pass':all(gates[k]for k in gates if k!='persistent_total_at_least_30_percent_faster_than_repeated'),'overall_pass':all(gates.values())};write(out/'result.json',result);print('FINAL',gates,speed,flush=True)
if __name__=='__main__':main()
