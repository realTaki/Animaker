"""Read-only actual bank replay parity and fail-closed validation. Not a new fitting arm."""
from pathlib import Path
import json,hashlib
from native_function_selection import select_native_function_bank
D=Path(__file__).resolve().parent;f=json.loads((D/'results/candidate-freeze.json').read_text());out=[]
for c in f['cases']:
 q=select_native_function_bank(c['all57ObservedHypotheses'])
 assert q['best']['mode']==c['commonInitialMode']and q['best']['strength']==c['commonInitialStrength']and q['distinctModeMargin']==c['distinctModeMargin']and q['eligible']
 out.append({'case':c['case'],'best':q['best'],'second':q['second'],'exactDistinctMargin':q['distinctModeMargin'],'all57PriorActualHypothesesReplayed':True})
for rows in [[dict(mode='x',strength=.5,dataScore=float('nan')),dict(mode='y',strength=.5,dataScore=1)], [dict(mode='x',strength=.5,dataScore=1)] ,[dict(mode='x',strength=.5,dataScore=1),dict(mode='x',strength=.5,dataScore=2)], [dict(mode=None,strength=.5,dataScore=1),dict(mode='y',strength=.5,dataScore=2)]]:
 try:select_native_function_bank(rows);raise AssertionError('invalid bank accepted')
 except ValueError:pass
q=select_native_function_bank([dict(mode='x',strength=.5,dataScore=1),dict(mode='y',strength=.5,dataScore=1)]);assert not q['eligible']
res={'sourceFreezeSHA':hashlib.sha256((D/'results/candidate-freeze.json').read_bytes()).hexdigest(),'actualBankReplay':out,'invalidInputGuardsPassed':4,'equalScoreAmbiguityAbstentionGuard':True,'scope':'Pure post-freeze reproducibility/engineering seam, actual prior measured bank only; no candidate, no render, no new scientific experiment.'}
(D/'results/selection-replay.json').write_text(json.dumps(res,indent=2));print(json.dumps(res,indent=2))
