from pathlib import Path
import nbformat as nf
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
s=InteractiveShell.instance();nb=nf.v4.new_notebook(metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}})
def md(x):nb.cells.append(nf.v4.new_markdown_cell(x))
def code(x):
 c=nf.v4.new_code_cell(x);c.execution_count=1+sum(k.cell_type=='code'for k in nb.cells)
 with capture_output() as cap:r=s.run_cell(x,store_history=False)
 assert r.success,r.error_in_exec
 if cap.stdout:c.outputs.append(nf.v4.new_output('stream',name='stdout',text=cap.stdout))
 if cap.stderr:c.outputs.append(nf.v4.new_output('stream',name='stderr',text=cap.stderr))
 for o in cap.outputs:c.outputs.append(nf.v4.new_output('display_data',data=o.data,metadata=o.metadata))
 nb.cells.append(c)
md(Path('README.md').read_text())
code("""import json
from pathlib import Path
from IPython.display import display,Image
r=json.loads(Path('RESULT.json').read_text())
print(r['verdict'])
for a,v in r['arms'].items():
 print(a,v['passes'],'/',v['total'],v['gates'])
 print(v['pooled_actual_conveyor_XZ_residual_mm_s'],v['pooled_actual_persistent_low_material_vertex_count'])
 print(v['actual_mid_proper_pairs_by_owner'])
print('B comparative:',r['B_comparative_passes'],'/',r['B_comparative_total'],r['B_comparative'])
""")
md('## Original broad native material observation: source-only visual diagnosed detached decorative undersides')
code("display(Image(filename='actual-source-sole-qualification.png',width=1100))")
md('## Corrected connected real outsole-only source observation; same acquisition recipe and thresholds')
code("display(Image(filename='actual-source-sole-corrected.png',width=1100))")
md('## Actual held dense native sole trajectories, source-proxy depth and contact')
code("display(Image(filename='actual-held-sole-trajectories.png',width=1000))")
code("display(Image(filename='actual-held-contact-metrics.png',width=1300))")
md('## Actual ordinary native source-derived transition midpoint views')
code("display(Image(filename='actual-stock-board.jpg',width=1100))")
md(Path('archive-scope.md').read_text());nf.validate(nb);nf.write(nb,'experiment.ipynb');print('Executed reader cells',sum(x.cell_type=='code'for x in nb.cells))
