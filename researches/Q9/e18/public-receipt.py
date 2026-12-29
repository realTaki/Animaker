from pathlib import Path
import json,hashlib,platform
D=Path('.')
a=json.load(open('export-receipt.json'));b=json.load(open('eval-private/truth-export.json'))
def safe(x):return {k:v for k,v in x.items()if k not in ['cuff','obs_cuff_ids']}
(D/'native-export-scalar.json').write_text(json.dumps({'candidates':{k:safe(v)for k,v in a.items()},'true_source_context':{k:safe(v)for k,v in b.items()},'private_native_receipt_sha':hashlib.sha256((D/'export-receipt.json').read_bytes()).hexdigest()},indent=2)+'\n')
a=json.load(open('A-initialization-receipt.json'));b=json.load(open('C-fit-receipt.json'));r=json.load(open('evaluation/result.json'))
(D/'run-receipt.json').write_text(json.dumps({'machine':platform.machine(),'start_utc':(D/'start.utc').read_text().strip(),'prereg_utc':(D/'prereg.utc').read_text().strip(),'actual_A_freeze_utc':(D/'A-freeze.utc').read_text().strip(),'joint_candidate_freeze_utc':(D/'candidate-freeze.utc').read_text().strip(),'actual_end_utc':(D/'end.utc').read_text().strip(),'independent_chart_compute_seconds':a['chart_seconds'],'A_ray_initialization_seconds':a['A_initializer_seconds'],'actual_single_C_fit_seconds':b['fit_seconds'],'held_eval_seconds':r['seconds'],'native_export_stock_wall':'Not separately timed; exact output/readback saved.','actual_author_visual':'C visibly recovers some local sternum/abdominal relief, but source paired rounded volume still undercorrected and rim shading/faceting persists; no art acceptance. Actual source-relative strict pairs0 both all sampled states. Strict comparison6/7, held depth gain19.741% misses20.'},indent=2)+'\n')
