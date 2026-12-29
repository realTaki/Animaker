"""Original scalar result without native source local ids, private result integrity preserved."""
from pathlib import Path
import json,hashlib
D=Path(__file__).parent;p=D/'result.json';r=json.loads(p.read_text());r['exact_private_result_sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
for i,c in enumerate(r['actual_chart_rows'],1):c.pop('native_owner');c['chart_label']=f'Chart {i}'
r['public_scope']='Scalar-only original held metrics, source geometry/label/sample hashes; generated source owner ordinals omitted. Original actual arrays privately retained.'
for m in 'AB':
    v=json.loads((D/f'candidate-{m}.json').read_text());r['equal_owner_macro'][m]['actual_prediction_total_CPU_seconds']=sum(a['candidate_CPU_seconds']for a in v.values())
(D/'result-public.json').write_text(json.dumps(r,indent=2)+'\n')
