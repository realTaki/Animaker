import nbformat as n
from nbclient import NotebookClient
from pathlib import Path
D=Path(__file__).resolve().parent;R=D.parent
m=n.v4.new_markdown_cell;c=n.v4.new_code_cell
nb=n.read(R/'experiment.ipynb',as_version=4)
nb.cells.extend([
m('## Follow-up C: local coherent gradient and true native geometry constraints\nA/B original results above remain unchanged. Their failures localized to the existing native navel fold: three adjacent points bound to separate triangle frames, two at edges; actual body frame rotations 9.47/26.53/15.70°. New C uses only a shared local affine body displacement gradient and actual pose-neutral seam/edge/area constraints. The previously evaluated 24 states are **development regression**, not independent holdout; nine new declared combinations use the same actual author interpolated controls and fresh half-joint poses.'),
c("C=Path('C-followup')\nf=json.loads((C/'fit-c-receipt.json').read_text())\nz=json.loads((C/'result-c.json').read_text())\nprint('C prereg',z['C_prereg_sha256'],'C native freeze',z['C_candidate_freeze_sha256'])\nprint('Actual local editable vertices',f['support']['local_editable_vertices'],'/1814; fixed openings',f['protected_openings'])\nprint('Fit constraints',f['constraints_count'],'initial/final min',f['initial_constraints_min'],f['final_constraints_min'],'additional wall',f['wall_s'],'s')"),
m('Actual native posed historical diagnostic: face209 area preserved much more plausibly by C. This is an already observed regression witness, not a held evaluation.'),
c("display(Image(filename=str(C/'actual-local-wire.png')))"),
m('Actual ordinary stock native source/B/C comparison across fresh held states.'),
c("display(Image(filename=str(C/'actual-comparison-c.jpg')))"),
c("for scope,v in z['summary'].items():\n print(scope)\n for k in 'BC':\n  q=v[k]\n  print(k,'absolute',q['pass_count'],'/',q['gate_count'],'RMS mm',q['mean_rms_mm'],'min area ratio',q['min_area_ratio'],'max new self',q['max_new_self'],'max cross',q['max_cross'])\n  print(q['absolute_gates'])\nprint('C strict overall',z['verdict'])")
])
nb.cells.append(c("d=json.loads((C/'failure-c-diagnosis.json').read_text())\nprint('Actual remaining states',len(d['remaining']))\nprint('Distinct new C face pairs',sorted(set(tuple(p) for row in d['remaining'] for p in row['C']['new_pair_IDs'])))\nprint('Remaining native pose families',sorted(set(row['pose'] for row in d['remaining'])))"))
NotebookClient(nb,timeout=90,kernel_name='python3',resources={'metadata':{'path':str(R)}}).execute()
n.write(nb,D/'experiment-combined.ipynb')
