"""Exploratory post-freeze directional-error diagnosis; does not alter any candidate."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--frozen-workdir',type=Path,required=True);ap.add_argument('--e9-truth',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
 root=a.frozen_workdir.resolve();F=root/'candidate';fr=json.load(open(F/'freeze.json'));result=json.load(open(root/'evaluation'/'result.json'));assert result['candidateFreezeSHA256']==sha(F/'freeze.json')
 for k,v in fr['files'].items():assert sha(root/k)==v
 ed=json.load(open(a.e9_truth/'receipt.json'));output=dict(scope='Exploratory, not preregistered; no refit or model selection. Actual known source visible observed depth sign of >5mm adjacent steps and raw relative rank by actual oracle semantic part.',frozenResultSHA256=sha(root/'evaluation'/'result.json'),freezeSHA256=sha(F/'freeze.json'),rows=[])
 for k in range(2):
  row=ed['groups']['train'][k];p=a.e9_truth/row['name'];assert sha(p)==row['truth_sha256']
  t=dict(np.load(p));z=t['depth_m'];lab=t['labels'];cand={x:np.load(F/v['file'])['depth_m'] for x,v in fr['rows'][k]['arms'].items()};valid=np.isfinite(cand['D-depth-only'])&t['mask'];gg=np.load(F/f'registered-depth-{k:02d}.npz')['gray']
  rr=dict(yaw=fr['rows'][k]['camera']['yaw_deg'],sourceTruthSHA256=sha(p),rawRankOverall=float(spearmanr(gg[valid],z[valid]).statistic),parts=[],stepGroups={})
  for part in np.unique(lab[valid]):
   m=valid&(lab==part)
   if m.sum()>=20:rr['parts'].append(dict(semanticPart=int(part),count=int(m.sum()),rawRank=float(spearmanr(gg[m],z[m]).statistic)))
  for group in ('cross','same'):
   actual=[];delta={x:[] for x in cand}
   for aa,bb in [(np.s_[:,:-1],np.s_[:,1:]),(np.s_[:-1,:],np.s_[1:,:])]:
    support=valid[aa]&valid[bb]
    diff=np.zeros(support.shape,float);diff[support]=z[bb][support]-z[aa][support]
    ok=support&(np.abs(diff)>.005);ok&=(lab[aa]!=lab[bb]) if group=='cross' else (lab[aa]==lab[bb])
    actual.extend(diff[ok])
    for name,v in cand.items():delta[name].extend(v[bb][ok]-v[aa][ok])
   actual=np.asarray(actual);rr['stepGroups'][group]=dict(count=int(len(actual)),arms={name:dict(correct=int(np.count_nonzero(np.sign(v)==np.sign(actual))),accuracy=float(np.mean(np.sign(v)==np.sign(actual)))) for name,v in delta.items()})
  output['rows'].append(rr)
 a.output.write_text(json.dumps(output,indent=2,allow_nan=False));print(json.dumps(output,indent=2))
if __name__=='__main__':main()
