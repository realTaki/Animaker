"""Postfreeze arithmetic over actual frozen score logs only; never render or alter candidates."""
from pathlib import Path
import json,hashlib,numpy as np
D=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
r=json.loads((D/'results/evaluation.json').read_text());f=json.loads((D/'results/candidate-freeze.json').read_text());s={}
for cid,c in r['actualCases'].items():
 if not c['localQualified']:continue
 t=c['actualSourceTruth']['trueSignedYaw'];v=f['cases'][cid]['actualScoredHypotheses'];side=c['actualSourceTruth']['actualNativeRingSide']
 s[cid]={'actualSourceAnchorQualified':c['anchorQualified'],'minWrongYawLossA':min(x['lossA']for x in v if x['signedYaw']!=t),'minWrongYawLossB':min(x['lossB']for x in v if x['signedYaw']!=t),'minWrongSameYawSideLossA':min(x['lossA']for x in v if x['signedYaw']==t and x['side']!=side),'minWrongSameYawSideLossB':min(x['lossB']for x in v if x['signedYaw']==t and x['side']!=side)}
pair=[v for v in s.values()if v['actualSourceAnchorQualified']]
rec={'sourceEvaluationSHA':sha(D/'results/evaluation.json'),'sourceFrozenCandidateLogSHA':sha(D/'results/candidate-freeze.json'),'postfreezeDescriptiveNoNewRenderOrFit':True,'actualCases':s,'pairedMeanWrongYawLossA':float(np.mean([x['minWrongYawLossA']for x in pair])),'pairedMeanWrongYawLossB':float(np.mean([x['minWrongYawLossB']for x in pair])),'scope':'Existing actual frozen scores only; extra anchor may increase wrong-yaw separation while nearest joint rival is wrong side at same yaw. NOT a new prereg gate, no new score or candidate.'}
(D/'results/signed-margin-attribution.json').write_text(json.dumps(rec,indent=2)+'\n')
