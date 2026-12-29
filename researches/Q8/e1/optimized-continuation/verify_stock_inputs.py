"""Read-only exact stock transfer/prediction verification. No scientific fitter or browser."""
import json,hashlib,sys
from pathlib import Path
D=Path(__file__).resolve().parent
H=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
J=lambda p:json.loads(Path(p).read_text())
assert len(sys.argv)==3;source=Path(sys.argv[1]).resolve();manifest=sys.argv[2]
assert H(D/'STOCK-INPUT.sha256')==manifest
expected={'held-candidates.json','candidate-output-freeze.json','actual-native-result.json','evaluation-private/held-truth.json','evaluation-private/stock-expected.json','run-final-receipt.json','stock_phx.py','verify_stock_inputs.py','run_measured.py','PHX-STOCK-READINESS.json','stock-support/q8_stock.mjs','stock-support/q8_stock.bundle.js','stock-support/THREE-LICENSE.txt','stock-support/STOCK-SUPPORT.sha256'}
seen=set()
for l in (D/'STOCK-INPUT.sha256').read_text().splitlines():
 h,p=l.split(maxsplit=1);assert p not in seen and p in expected and H(D/p)==h;seen.add(p)
assert seen==expected
r=J(D/'run-final-receipt.json');assert r['result_status']=='complete frozen optimized Dot CPU held result; pending separate authorized PHX native stock'
assert [s['stage']for s in r['stages']]==['final-cache-readback','final-source-physical-readback','final-pure-calibration','final-held-acquisition','final-held-inversion','final-held-native']
assert all(s['returncode']==0 and s['stop_reason']is None for s in r['stages'])
cfg=J(D/'evaluation-private/stock-expected.json');native=J(D/'actual-native-result.json');truth=J(D/'evaluation-private/held-truth.json');pred=J(D/'held-candidates.json');fr=J(D/'candidate-output-freeze.json')
assert H(source)==cfg['source_sha256']==native['actual_source_sha256']==truth['source_sha256']==J(D/'PHX-STOCK-READINESS.json')['actual_source_sha256']
assert H(D/'held-candidates.json')==native['actual_candidate_freeze_sha256']==fr['candidate_sha256']
assert H(D/'evaluation-private/held-truth.json')==native['actual_private_truth_sha256']
assert len(pred['rows'])==len(truth['cases'])==18 and len(cfg['states'])==55
# Original stock_phx.py independently verifies 55 state controls, source T times,
# native source/bundle/lifecycle identity before it starts a browser.
print(json.dumps({'scope':'Exact transferred optimized Dot CPU stage-exit and candidate/source/stock input custody, permission to launch browser separate.', 'manifest_sha256':manifest,'cpu_run_receipt_sha256':H(D/'run-final-receipt.json'),'cpu_prefit_sha256':r['prefit_sha256'],'candidate_sha256':H(D/'held-candidates.json'),'truth_sha256':H(D/'evaluation-private/held-truth.json'),'native_result_sha256':H(D/'actual-native-result.json'),'stock_expected_sha256':H(D/'evaluation-private/stock-expected.json'),'source_sha256':H(source),'all_CPU_stages_exit0':True,'stock_state_count':55},indent=2),flush=True)
