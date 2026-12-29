"""Reporting only; original numerical gates, stronger explicit split stage/receipt identity."""
import json,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
H=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
J=lambda p:json.loads(Path(p).read_text())
run=J(D/'run-final-receipt.json');out={'scope':'Actual Q8/e1 scoped native expression-control inverse, exact cached forward continuation; original operational STOP preserved. Not broad learned head/hair/JEPA or character reconstruction.','original_source_qualification_STOP':H(D/'PHASE1-STOP-SHA256SUMS'),'appended_source_only_qualified':H(D/'mouth-curve-qualification.json'),'original_CPU_operational_STOP':H(D.parent/'run-final-receipt.json'),'source_cache_formal_5_of_6_STOP':H(D.parent/'static-cache-qualification/qualification-result.json'),'separate_real_tie_qualified':H(D.parent/'tie-native-qualification/qualification-result.json'),'locked_prefit':H(D/'OPTIMIZED-PREFIT.sha256'),'actual_run':run}
out['actual_phx_stock_stage_receipt']=J(D/'PHX-stock-run-receipt.json')if(D/'PHX-stock-run-receipt.json').exists()else None
if (D/'actual-native-result.json').exists():
 n=J(D/'actual-native-result.json')
 stock_available=all((D/p).exists()for p in ('STOCK-INPUT.sha256','actual-stock-receipt.json','stock-cleanup.json','PHX-stock-run-receipt.json','PHX-stock-input-verified.json'))
 stock=J(D/'actual-stock-receipt.json')if stock_available else None
 cleanup=J(D/'stock-cleanup.json')if stock_available else None
 stage=out['actual_phx_stock_stage_receipt']
 cpu_gate=run['prefit_sha256']==H(D/'OPTIMIZED-PREFIT.sha256')and run['result_status']=='complete frozen optimized Dot CPU held result; pending separate authorized PHX native stock'and [x['stage']for x in run['stages']]==['final-cache-readback','final-source-physical-readback','final-pure-calibration','final-held-acquisition','final-held-inversion','final-held-native']and all(x['returncode']==0 and x['stop_reason']is None for x in run['stages'])
 identity=False
 if stock_available:
  inp=J(D/'PHX-stock-input-verified.json');cfg=J(D/'evaluation-private/stock-expected.json')
  m=H(D/'STOCK-INPUT.sha256');candidate=H(D/'held-candidates.json')
  files_exact=all(H(D/l.split(maxsplit=1)[1])==l.split(maxsplit=1)[0]for l in (D/'STOCK-INPUT.sha256').read_text().splitlines())
  identity=bool(files_exact and stage.get('returncode')==0 and stage.get('command')and stage['command'][-1]==m and any(str(p).endswith('stock_phx.py')for p in stage['command'])
   and inp.get('manifest_sha256')==m and inp.get('all_CPU_stages_exit0')and inp.get('cpu_run_receipt_sha256')==H(D/'run-final-receipt.json')and inp.get('cpu_prefit_sha256')==H(D/'OPTIMIZED-PREFIT.sha256')
   and inp.get('candidate_sha256')==candidate and inp.get('native_result_sha256')==H(D/'actual-native-result.json')and inp.get('stock_expected_sha256')==H(D/'evaluation-private/stock-expected.json')
   and inp.get('truth_sha256')==H(D/'evaluation-private/held-truth.json')and inp.get('source_sha256')==H(D/'source.glb')
   and stock.get('stock_input_manifest_sha256')==m and stock.get('frozen_candidate_sha256')==candidate and stock.get('actual_expected_config_sha256')==inp['stock_expected_sha256'] and candidate==n['actual_candidate_freeze_sha256']==J(D/'candidate-output-freeze.json')['candidate_sha256']
   and [(x['id'],x['arm'])for x in stock['states']]==[(x['id'],x['arm'])for x in cfg['states']])
 stock_gate=bool(cpu_gate and identity and stock['all_native_cpu_reference_within_.05mm'] and len(stock['states'])==stock['native_expected_state_count']==55 and cleanup.get('scratch_removed')and cleanup.get('endpoint_closed')and cleanup.get('ownership_complete')and not cleanup.get('remaining_owned_pids')and not cleanup.get('cleanup_errors'))
 stat=n['actual_per_clip'];absolute_A=all(all(v['A']['gates'].values())for v in stat.values());absolute_B=all(all(v['B']['gates'].values())for v in stat.values());relative=all(all(v['relative'].values())for v in stat.values());speed=all(n['speed']['gates'].values())
 out.update(actual_native_result_sha256=H(D/'actual-native-result.json'),actual_per_clip=stat,actual_speed=n['speed'],actual_time=n['times'],actual_CPU_stage_gate=cpu_gate,actual_PHX_stage_and_transfer_identity_gate=identity,actual_stock_native_gate=stock_gate,actual_stock_receipt_sha256=H(D/'actual-stock-receipt.json')if stock_available else None,A_absolute=absolute_A and stock_gate,B_absolute=absolute_B and stock_gate,B_relative=relative,efficiency=speed,scoped_success=absolute_B and stock_gate and relative and speed,status='SCOPED PASS' if absolute_B and stock_gate and relative and speed else 'strict comparison reject or incomplete validation')
else:out['status']=run['result_status']
with (D/'FINAL-RESULT.json').open('x')as f:json.dump(out,f,indent=2,allow_nan=False);f.write('\n')
print(json.dumps({k:v for k,v in out.items()if k not in ('actual_per_clip','actual_run')},indent=2))
