"""Post-freeze actual official teardown repeat; original primary comparator retained."""
import argparse,json,os,subprocess,time,hashlib
from pathlib import Path
import numpy as np
from evaluate import compare,read,write,sha
def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--blender',type=Path,required=True);a=p.parse_args();D=a.root.resolve();T=D/'terminate-trials';O=D/'terminate-evaluation';O.mkdir(exist_ok=False)
 f=read(T/'candidate-freeze.json');t=read(T/'timing.json');base=read(D/'baseline-snapshot.json');p0=read(D/'evaluation/result.json');ref=read(D/'evaluation/A1-snapshot.json')
 assert sha(D/'evaluation/result.json')=='c70d1bd7874f82ed4d557fe8b3b94ad3179c33e7d108d614d50fd79928068c5c';assert sha(D/'protocol-terminate.md')==f['protocol_sha256'];assert sha(T/'timing.json')==f['timing_sha256'];assert sha(D/'baseline.blend')==f['baseline_sha256'];assert len(f['files'])==3
 env=os.environ.copy();env.update({'HOME':str(D/'home'),'XDG_CONFIG_HOME':str(D/'home/.config'),'XDG_CACHE_HOME':str(D/'home/.cache'),'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'})
 rows=[]
 ref_n={k:v for k,v in ref['inventory'].items()if k!='expected_one_edit_targets'}
 for x in t['rows']:
  name='C'+str(x['repeat']);fpath=T/name/'final.blend';assert sha(fpath)==f['files'][name+'/final.blend'];dest=O/(name+'-snapshot.json');cap=''
  if x['repeat']==1:cp=O/'C1-capture';cp.mkdir();cap=str(cp)
  with (O/(name+'.log')).open('w')as log:
   subprocess.run([str(a.blender),'--background',str(fpath),'--python-exit-code','19','-P',str(D/'run_snapshot.py'),'--',str(D),str(dest),cap],env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=180)
  r=read(dest);v=compare(base,r);n={k:z for k,z in r['inventory'].items()if k!='expected_one_edit_targets'};v.update({'name':name,'candidate_sha256':sha(fpath),'actual_snapshot_sha256':sha(dest),'semantic_equals_original_A1':n==ref_n,'evaluated_world_equals_original_A1':r['evaluated']==ref['evaluated']});rows.append(v);print(name,v['gates'],v['semantic_equals_original_A1'],v['evaluated_world_equals_original_A1'],flush=True)
 s=[x['total_seconds']for x in t['rows']];mem=[x['peak_process_tree_rss_bytes']for x in t['rows']];warm=[v['external_response_seconds']for x in t['rows']for v in x['stages']];a0=p0['timings']['A']['median_total_seconds'];c=float(np.median(s));g={'all_3_expected_edit_gates':all(all(x['gates'].values())for x in rows),'all_3_semantically_equal_original_A1':all(x['semantic_equals_original_A1']for x in rows),'all_3_evaluated_world_equal_original_A1':all(x['evaluated_world_equals_original_A1']for x in rows),'persistent_total_at_least_30_percent_faster_than_original_repeated':c<=.70*a0}
 write(O/'result.json',{'scope':'prospective teardown-only repeat, former A comparator fixed; primary SIGINT negative unchanged','primary_result_sha256':sha(D/'evaluation/result.json'),'candidate_freeze_sha256':sha(T/'candidate-freeze.json'),'baseline_snapshot_sha256':sha(D/'baseline-snapshot.json'),'original_A1_snapshot_sha256':sha(D/'evaluation/A1-snapshot.json'),'outcomes':rows,'timings':{'total_seconds':s,'median_total_seconds':c,'median_peak_rss_bytes':float(np.median(mem)),'peak_rss_bytes':mem,'warm_edit_response_seconds':warm,'median_warm_edit_response_seconds':float(np.median(warm)),'speed_reduction_vs_original_A':1-c/a0,'server_exit_codes':[x['server_exit_code']for x in t['rows']]},'gates':g,'passed':all(g.values())})
 print(g,s,flush=True)
if __name__=='__main__':main()
