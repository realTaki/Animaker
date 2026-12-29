"""Reader generated from archived actual original source-only e91 evidence, no experiment rerun."""
from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient
D=Path(__file__).resolve().parent
nb=nbf.v4.new_notebook(cells=[nbf.v4.new_markdown_cell((D/'README.md').read_text()),nbf.v4.new_code_cell('''import json,hashlib
from pathlib import Path
H=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
J=lambda p:json.loads(Path(p).read_text())
q=J("source-qualification.json")
c=J("source-contact-qualification.json")
r=J("recovery-receipt.json")
for line in Path("recovered-original-files.sha256").read_text().splitlines():
    h,p=line.split(maxsplit=1)
    assert H(p)==h
assert H("qualify-first.py")==Path("source-prefreeze-first.sha256").read_text().split()[0]
assert H("qualify.py")==Path("source-prefreeze.sha256").read_text().split()[0]
for line in Path("source-contact-prefreeze.sha256").read_text().splitlines():
    h,p=line.split(maxsplit=1)
    assert H(p)==h
assert H("source-qualification.json")==r["historical_source_schema_receipt_sha256"]
assert H("source-contact-qualification.json")==r["historical_source_contact_receipt_sha256"]
print("Exact historical stage receipts and original source prefreeze code verified")
print("Source schema qualified:",q["qualification"])
print("Native nodes / reachable / inert name-only:",q["original_nodes"],q["original_scene_active_nodes"],q["original_inert_unshown_name_only_nodes"])
print("Native owners / skin / joints / clips:",q["original_owner_count"],q["original_skin_count"],q["source_skin_native_joints"],q["original_clip_count"])
print("Conflicting accessor roles:",q["active_roles_conflict_count"])'''),nbf.v4.new_code_cell('''assert sum(c["source_body_ordinary_actual_proper_counts"].values())==1366
print("Original ordinary source development only",c["dev_clip"],c["dev_phase"])
print("Ordinary owner roster:",c["source_context"]["actual_ordinary_body_face_owner_count"])
print("Original source inherited strict pair occurrences:",c["source_body_ordinary_actual_proper_total"])
print("Actual scalar/batched subset faces / broadphase / proper:",c["source_head_actual_subset_size"],c["source_scalar_batched_actual_candidate_count"],c["source_scalar_batched_actual_proper_count"])
print("Subset exact parity:",c["source_scalar_batched_exact_parity"])
assert not r["final_prospective_release_or_candidate_available"]
assert not r["actual_source_held_result_available"]
print("Archive disposition:",r["status"])''')])
nb.metadata.kernelspec={'display_name':'Python 3','language':'python','name':'python3'}
NotebookClient(nb,timeout=30,kernel_name='python3',resources={'metadata':{'path':str(D)}}).execute()
assert not any(o.get('output_type')=='error' for c in nb.cells if c.cell_type=='code' for o in c.outputs)
with (D/'experiment.ipynb').open('x') as f:nbf.write(nb,f)
