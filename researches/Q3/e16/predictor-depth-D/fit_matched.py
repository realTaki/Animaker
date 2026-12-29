"""Conditional separate safe-support A/B/D matched fit. No native hidden truth or held observations."""
from pathlib import Path
import json,hashlib,ast,collections,numpy as np
H=Path(__file__).resolve().parent;E=H.parent/'animake-q3e16-native-visible-depth-62';E15=H.parent/'animake-q3e15-thin-lock-representation-62';E11=H.parent/'animake-q3e11-visible-parts-62';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();Q=H/'qualification';r=json.loads((Q/'result.json').read_text());assert r['admitted'] and all(r['gates'].values()),'D metric gate failed, no fit!'
def fn(p,n):
 q=next(x for x in ast.parse(p.read_text()).body if isinstance(x,ast.FunctionDef)and x.name==n);ns={'np':np,'collections':collections};exec(compile(ast.Module(body=[q],type_ignores=[]),str(p),'exec'),ns);return ns[n]
sections=fn(E15/'fit.py','sections');fps=fn(E11/'fit.py','farthest');frame=fn(E/'fit.py','shared_frame');files={'A':'A-safe-support.npz','B':'B-safe-native-depth-support.npz','D':'D-safe-estimated-depth-support.npz'};data={k:np.load(Q/v,allow_pickle=False)for k,v in files.items()};O=H/'fit-matched';assert not O.exists();O.mkdir(mode=0o700);parts={k:[]for k in files};ids={k:[]for k in files};rows=[]
for q in r['matched_safe_support']:
 i=q['id'];n=q['matched_sample_cap'];assert n>=18;S={}
 for k,p in data.items():
  z=p['points'][p['labels']==i];assert len(z)>=n;S[k]=z[fps(z,n)]
 o,u=frame(S['A']);rec={'id':i,'actual_match_count':n,'shared_A_frame_origin':o.tolist(),'shared_A_frame_axes':u.tolist()}
 for k,z in S.items():
  T,V,F,W=sections((z-o)@u.T,17);T=T@u+o;V=V@u+o;assert len(T)==64 and np.isfinite(T).all();parts[k].append(T);ids[k].extend([i]*len(T));np.savez_compressed(O/f'{k}-rails-{i}.npz',vertices=V,faces=F);rec[k+'_sample_sha256']=hashlib.sha256(z.tobytes()).hexdigest()
 rows.append(rec)
for k in files:
 T=np.concatenate(parts[k]);I=np.array(ids[k],np.uint8);assert len(T)==len(I)==320;np.save(O/f'{k}-triangles.npy',T,allow_pickle=False);np.save(O/f'{k}-ids.npy',I,allow_pickle=False)
receipt={'qualification_sha256':sha(Q/'result.json'),'same_source_common_safe_support':True,'same_exact_fit_operator_sha256':sha(E15/'fit.py'),'same_triangles_per_arm':320,'targets':rows,'support_files_sha256':{k:sha(Q/v)for k,v in files.items()},'output_meshes_sha256':{k:sha(O/f'{k}-triangles.npy')for k in files},'output_ids_sha256':{k:sha(O/f'{k}-ids.npy')for k in files},'hidden_observation_excluded':'Native B input true camera-visible depth only on same safe target masks; no source hidden/held geometry.'};(O/'fit-receipt.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n');print('actual matched safe A/B/D',sha(O/'fit-receipt.json'))
