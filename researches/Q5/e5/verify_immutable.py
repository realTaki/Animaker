"""Verify the actual obtained source/outputs and opaque review lineage without duplicated blind rasters."""
from pathlib import Path
import argparse,hashlib,json
from PIL import Image
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def verify(root,repo):
 R=Path(root);repo=Path(repo);P=json.loads((R/'prompts.json').read_text());A=json.loads((R/'acquisition-seal.json').read_text());K=json.loads((R/'sealed-review-key.json').read_text());B=json.loads((R/'blind-review/roster.json').read_text());ref={z['role']:z for z in P['anchors']};assert A['prereg_sha256']==sha(R/'prereg.sha256')and A['prompts_sha256']==sha(R/'prompts.json')and K['acquisition_seal_sha256']==sha(R/'acquisition-seal.json')
 for h,n in map(str.split,(R/'prereg.sha256').read_text().splitlines()):assert sha(R/n)==h,n
 for z in ref.values():assert sha(repo/z['repo_path'])==z['sha256']
 observed=[z['role']+'/'+z['arm']for z in A['rows']];assert observed==P['acquisition_order']and A['acquired_calls']==8 and A['successes']==8 and A['failures']==0
 for r in A['rows']:
  f=R/r['raw'];assert sha(f)==r['raw_sha256'];n=len(f.read_bytes());assert n==r['bytes'];rec=json.loads((R/f"receipts/{r['role']}-{r['arm']}.json").read_text());assert rec['raw_sha256']==r['raw_sha256']and rec['start']==r['start']and rec['end']==r['end'];assert r['prompt_sha256']==hashlib.sha256(P['prompts'][r['arm']].encode()).hexdigest()
  for q in r['actual_refs']:
   p=R/q['path']if q['path'].startswith('raw/')else repo/q['path'];assert sha(p)==q['sha256'];
  with Image.open(f)as im:assert im.size==(r['width'],r['height'])and im.mode==r['mode']
 for q in B['rows']:
  k=K['map'][q['opaque_id']];assert k['role']==q['role']and k['sha256']==q['sheet_sha256']==sha(R/k['source_file']);assert q['anchor_sha256']==ref[q['role']]['sha256']
 print('Prereg source',len((R/'prereg.sha256').read_text().splitlines()),'files; exact role anchors',len(ref),'raw outputs',len(observed),'opaque finals',len(B['rows']))
 return A
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent);p.add_argument('--repo',type=Path,required=True);a=p.parse_args();verify(a.root,a.repo)
