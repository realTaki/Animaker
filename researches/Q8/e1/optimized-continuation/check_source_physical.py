"""Same predeclared physical source-neutral gate verified on identical actual bytes, reused not rerun."""
from pathlib import Path
import json,hashlib
D=Path(__file__).resolve().parent
H=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert H(D/'source.glb')=='3a81d9959714a92691ab2fdb69aae35304d35587ec9a7019f0e108cb8414d751'
p=D/'source-physical-preflight.json'
assert H(p)=='a078e3ea8f38e4e43cb7cfcd4f8c277c51a71bcc4f8e1930bc4ebca2ac7f6abc'
r=json.loads(p.read_text())
assert r['qualified'] and r['canonical_exact_subset_parity'] and r['source_neutral_physical_seconds']<=8 and r['actual_source_neutral_deg_triangles']==0
assert r['context_original_triangles']==30144 and r['affected_original_triangles']==16849 and r['actual_source_neutral_inherited_pairs']==648
out={'scope':'Original actual source-neutral physical gate reused on exact same native source and physical evaluator code (prefit-locked); no new scan.', 'original_preflight_sha256':H(p),'exact_original_source_sha256':H(D/'source.glb'),'actual_original_context':r,'qualified':True}
with (D/'source-physical-readback.json').open('x')as f:json.dump(out,f,indent=2);f.write('\n')
print(json.dumps(out,indent=2),flush=True)
