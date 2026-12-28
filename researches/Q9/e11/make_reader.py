from pathlib import Path
import nbformat as n
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
import os
d=Path(__file__).resolve().parent
m=lambda s:n.v4.new_markdown_cell(s)
c=lambda s:n.v4.new_code_cell(s)
nb=n.v4.new_notebook(cells=[
 m("""# Q9/e11 · Continuous anatomical body junctions

**Result: both actual observation qualification stages failed; the intended topology comparison was not executed.**

The intended question is whether semantic connected shoulder/hip branches improve shape and held native deformation relative to separated loft primitives at an equal 5,970-face budget with the same weight rule. The real, privately authorized PS_Female skin component is one connected torso/limb source (5,970 triangles; five attachment loops), not a synthetic reference. Its native skin could be evaluated under transferred actual Pilot Run/Guard rotation keys. No candidate was fit or exported because observable cross-sectional support was insufficient.

User-provided topology illustrations guide general flow only. No peer donor mesh or raw source arrays are included. See the unchanged [primary protocol](protocol.md), [registered observation amendment](observation-amendment.md) and [source terms/replay](README.md)."""),
 m("""## 1. Actual measured acquisition support

The original six calibrated horizontal views were read from the actual isolated native body. One approved amendment added four training views (yaw 0/180, elevation ±40°), selected nonaxial arm views, and searched the common neck endpoint using only development-mask support. The original 10% branch-missing ceiling and station minimum 6/8 were preserved. The following uses only the two stored exact observed support receipts; no fit or held view is opened."""),
 c("""import json
from pathlib import Path
from IPython.display import display, Image, Markdown
p=Path('.')
v1=json.loads((p/'qualification-receipt.json').read_text())
v2=json.loads((p/'qualification-v2-receipt.json').read_text())
names=['torso','arm.L','arm.R','leg.L','leg.R']
data=[v1,v2]
lines=['| Branch | Original | Axis-aware + four train views |','|---|---:|---:|']
for k in names:
    row=[q['support_by_branch'][k] for q in data]
    lines.append(f"| {k} | {row[0]['valid']}/{row[0]['total']} (min {row[0]['minimum_station_support']}/8) | {row[1]['valid']}/{row[1]['total']} (min {row[1]['minimum_station_support']}/8) |")
display(Markdown('\\n'.join(lines)))
for q in data:
    assert q['A_B_fit_count']==q['held_evaluations']==0
    print(f"{q['stage']}: {q['total_valid']}/{q['total_rays']} support. {q['verdict']}")"""),
 c("""display(Image(filename='private/qualification-diagnostic/actual-support-comparison.jpg'))"""),
 m("""## 2. What failed and why

Stage 1 actual front/back triangle-ray witness showed that near-axial arm views miss the open cuff and native arm cavity, and the original neck station exceeds observable surface coverage. Stage 2 recovers arm support entirely, and the fixed depth search moves the neck endpoint to an observable station. However, at shoulder-near torso station 6 only three radial directions remain qualified. This violates the unchanged station rule, even while the global support is almost complete.

The post-stop diagnostics use the original frozen masks; no new generation or held evaluation. The source itself is private and original source triangle witness data is represented here only by aggregate counts."""),
 c("""d=json.loads((p/'private/qualification-diagnostic/diagnostic-v2.json').read_text())
rr=d['station_ray_first_exits']
print('Torso failed station:',d['station'])
print('Qualified rays:',sum(x['qualified'] for x in rr),'/',len(rr))
print('Exit distances (mm; None = no exit through 250 mm):',[x['intersection_first_exit_mm'] for x in rr])
print('V2 extra mask render seconds:',v2['actual_new_mask_render_seconds'])
print('V2 measured qualification seconds:',v2['actual_support_evaluation_seconds'])
print('V2 actual query counts:',v2['query_counts'])
assert sum(x['qualified'] for x in rr)==3
"""),
 m("""## 3. Conclusion and actionable scope

- Axis-aware calibrated views directly improved support from 222/328 to 323/328 rays; this is not a held topology result. Additional input views and a changed development-masking policy jointly caused the improvement; there is no claim that either factor independently explains all gains.
- A shared unpartitioned torso + arm silhouette still lacks reliable shoulder-near cross-section support. A future separately locked method could use semantic branch partition/visible armpit/root cues. No additional variant was run here.
- Intended separated-vs-connected geometry, matched budget, physical crossing and native deformation gates remain **unmeasured**, not rejected or passed. [Original and revised qualification code](README.md) can be replayed with separately authorized exact external source data. No source arrays, donor screenshots or candidate GLBs are included.

The stopped result is useful for a robust modeling workflow: first verify that semantic observations actually determine all required local body sections before constructing or deforming a shared carrier.""")
 ],metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'},'language_info':{'name':'python'}})
# Actually execute only source-free stored-result presentation; never execute source private code from notebook.
# The PHX sandbox rejects socket creation for launching a notebook kernel.
# Execute actual stored-result Python cells in a local in-process IPython shell;
# preserve the real display outputs and execution counts, no synthetic MIME data.
oldcwd=Path.cwd();os.chdir(d)
try:
 shell=InteractiveShell.instance()
 for ix,cell in enumerate([x for x in nb.cells if x.cell_type=='code'],1):
  with capture_output(stdout=True,stderr=True,display=True) as cap:
   result=shell.run_cell(cell.source,store_history=True)
  if result.error_before_exec is not None:raise result.error_before_exec
  if result.error_in_exec is not None:raise result.error_in_exec
  cell.execution_count=ix;outs=[]
  if cap.stdout:outs.append(n.v4.new_output('stream',name='stdout',text=cap.stdout))
  if cap.stderr:outs.append(n.v4.new_output('stream',name='stderr',text=cap.stderr))
  for q in cap.outputs:outs.append(n.v4.new_output('display_data',data=q.data,metadata=q.metadata))
  cell.outputs=outs
finally:os.chdir(oldcwd)
nb.metadata['presentation_execution']='Actual in-process IPython stored-result-only execution; normal Jupyter socket startup blocked by sandbox. No scientific fit or rerender.'
n.write(nb,d/'experiment.ipynb')
print('notebook actual stored-result cells executed',sum(x.cell_type=='code'for x in nb.cells))
