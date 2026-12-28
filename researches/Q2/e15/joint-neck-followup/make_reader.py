"""Build and execute the one extension section, append these cells to canonical e15."""
from pathlib import Path
import nbformat as n
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
import os
p=Path(__file__).resolve().parent
m=n.v4.new_markdown_cell;c=n.v4.new_code_cell
cells=[
m("""## Joint neck transition · actual Manju follow-up (Q2/e15)
Read [the protocol](joint-neck/protocol.md) and original actual geometry evidence. A is the archived marker-head carrier, B the earlier narrower lower-only correction, C one new C2 broad lower-face/neck transition with the same number of scalar controls and exactly the same native triangles. The source is a previously observed AI video and fixed estimated cameras, not physical truth. Fitting uses only the frozen 21 training masks; report the 13 historical shape-level held views separately. Neither previous role art nor the new candidate is accepted."""),
c("""from pathlib import Path
import json, hashlib
joint_dir = Path('.') if Path('actual-joint-comparison.jpg').exists() else Path('joint-neck')
def joint_sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
for line in (joint_dir/'prereg-source.sha256').read_text().splitlines():
    h, path = line.split(None, 1)
    assert joint_sha(joint_dir/path.strip()) == h
joint_result = json.loads((joint_dir/'result.json').read_text())
joint_freeze = json.loads((joint_dir/'candidate-freeze.json').read_text())
assert joint_result['candidate_freeze_sha256'] == joint_sha(joint_dir/'candidate-freeze.json')
assert joint_result['C_sha256'] == joint_freeze['candidate_sha256']
assert joint_result['A_B_prior_exact_common_metrics']
print('Original source lock verified; C frozen', joint_result['C_sha256'][:16])
print('Controls / evaluations:', joint_freeze['actual_active_dof'], joint_freeze['solver']['nfev'])
print('Train visible source edge counts:', json.loads((joint_dir/'train-support.json').read_text())['group_counts'])"""),
m("""### Fixed held geometry and independent physical gates
The two quintic basis functions per lateral radius, depth radius and depth centre are jointly estimated from actual train-only silhouette sections and a physical neighboring-facet fairness loss. The lower-cut width is a mechanical prior because the garment hides it. Full [original fitter](joint-neck/fit_joint.py) and [actual evaluator](joint-neck/evaluate_joint.py) are retained for replay with the exact external role artifacts."""),
c("""h=joint_result['metrics']['held']; p=joint_result['physical']
print(f"13 held views, {h['neck']['slots']} visible neck and {h['jaw']['slots']} jaw slots")
print(f"{'Metric':34s} {'A':>10} {'B':>10} {'C':>10}")
table={
    'Mechanical flare ratio':joint_result['mechanical_flare_ratios'],
    'Visible neck MAE [px]':h['neck']['MAE_px'],
    'Visible jaw MAE [px]':h['jaw']['MAE_px'],
    'Whole contour [px]':{k:h['whole'][k]['ear_omitted']['symmetricContourPx'] for k in 'ABC'},
    'Neck p95 dihedral [deg]':{k:p[k]['neck']['p95_deg'] for k in 'ABC'},
    'Joint p95 dihedral [deg]':{k:p[k]['joint']['p95_deg'] for k in 'ABC'},
    'Joint edges >40 degrees':{k:p[k]['joint']['above40'] for k in 'ABC'},
    'Strict self crossings':{k:p[k]['mesh_report']['selfCrossings'] for k in 'ABC'}}
for key, v in table.items(): print(f"{key:34s} "+" ".join(f"{v[k]:10.4f}" for k in 'ABC'))
for k,v in joint_result['gates'].items(): print(('PASS ' if v else 'FAIL ')+k)
assert joint_result['numeric_verdict']=='reject'
print("Strict verdict:", sum(joint_result['gates'].values()),"/",len(joint_result['gates']),"REJECT")"""),
m("""### Actual fixed-camera and transition comparison
C reduces the visible lateral bowtie width but introduces a wrinkled lower transition; examine f086 and the sides of the neck. The source rear shown at f138 is a historical unqualified prior. These are actual CPU triangle clay and depth-tested lattice readbacks, not generated 3D renders or a rig qualification."""),
c("""from IPython.display import Image, display
for name,h in joint_result['actual_boards'].items():
    assert joint_sha(joint_dir/name)==h
    display(Image(filename=str(joint_dir/name),width=950))"""),
m("""### Decision
6/9 numeric gates and visual rejection. C's lower flare decreases substantially, but held neck edge error increases 13.9%, actual neck curvature fails, and 25 new broader transition edges exceed 40°. The prelocked six-control C2 field and its fairness objective do not make the physical inherited surface smooth. The strong lower-width prior also has no direct source truth beneath the collar. Keep the archived role, preserve this scoped negative and choose a coherent native jaw/neck transition rather than another iteration of the same narrowed cut. No refit or art promotion.""")
]
nb=n.v4.new_notebook(cells=cells, metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
# Actual in-process IPython execution: default sandbox blocks the local
# ZeroMQ kernel socket. Execute each source cell, capture native rich MIME
# outputs and streams, check exceptions; no fabricated outputs.
os.chdir(p)
shell=InteractiveShell.instance()
nb.metadata['execution_method']='Actual in-process IPython execution; local Jupyter socket denied'
count=0
for cell in nb.cells:
    if cell.cell_type!='code': continue
    count+=1
    with capture_output(stdout=True,stderr=True,display=True) as cap:
        executed=shell.run_cell(cell.source,store_history=False)
    executed.raise_error()
    cell.execution_count=count
    if cap.stdout: cell.outputs.append(n.v4.new_output('stream',name='stdout',text=cap.stdout))
    if cap.stderr: cell.outputs.append(n.v4.new_output('stream',name='stderr',text=cap.stderr))
    for item in cap.outputs:
        cell.outputs.append(n.v4.new_output('display_data',data=item.data,metadata=item.metadata))

n.write(nb,p/'extension-reader.ipynb')
print('Executed',len(cells),'cells')
