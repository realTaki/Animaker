"""Reporting only, all actual numeric files already frozen. No model, source or renderer execution."""
import json,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
H=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
J=lambda p:json.loads(Path(p).read_text())
run=J(D/'run-final-receipt.json');out={'scope':'Actual Q8/e1 scoped native expression-control inverse; not broad learned head/hair/JEPA or full role reconstruction.','original_source_qualification_STOP':H(D/'PHASE1-STOP-SHA256SUMS'),'appended_source_only_qualified':H(D/'mouth-curve-qualification.json'),'locked_prefit':H(D/'FINAL-PREFIT-SPLIT.sha256'),'actual_run':run}
out['actual_phx_stock_stage_receipt']=J(D/'PHX-stock-run-receipt.json') if (D/'PHX-stock-run-receipt.json').exists() else None
if (D/'actual-native-result.json').exists():
 n=J(D/'actual-native-result.json')
 stock_available=(D/'actual-stock-receipt.json').exists()and (D/'stock-cleanup.json').exists()
 stock=J(D/'actual-stock-receipt.json')if stock_available else None
 cleanup=J(D/'stock-cleanup.json')if stock_available else None
 stock_gate=bool(stock_available and out['actual_phx_stock_stage_receipt'] is not None and stock.get('frozen_candidate_sha256')==H(D/'held-candidates.json') and stock['all_native_cpu_reference_within_.05mm'] and len(stock['states'])==stock['native_expected_state_count']==55 and cleanup.get('scratch_removed')and not cleanup.get('cleanup_errors'))
 stat=n['actual_per_clip'];absolute_A=all(all(v['A']['gates'].values())for v in stat.values());absolute_B=all(all(v['B']['gates'].values())for v in stat.values());relative=all(all(v['relative'].values())for v in stat.values())
 speed=all(n['speed']['gates'].values())
 out.update(actual_native_result_sha256=H(D/'actual-native-result.json'),actual_per_clip=stat,actual_speed=n['speed'],actual_time=n['times'],actual_stock_native_gate=stock_gate,actual_stock_receipt_sha256=H(D/'actual-stock-receipt.json')if stock_available else None,A_absolute=absolute_A and stock_gate,B_absolute=absolute_B and stock_gate,B_relative=relative,efficiency=speed,scoped_success=absolute_B and stock_gate and relative and speed,status='SCOPED PASS' if absolute_B and stock_gate and relative and speed else 'strict comparison reject or incomplete validation')
else:
 out['status']=run['result_status']
with (D/'FINAL-RESULT.json').open('x')as f:json.dump(out,f,indent=2,allow_nan=False);f.write('\n')
print(json.dumps({k:v for k,v in out.items()if k not in ('actual_per_clip','actual_run')},indent=2))
