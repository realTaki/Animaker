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
 print(v['mean_held_native_affected_world_RMS_mm'],v['mean_held_local_angle_RMS_deg'],v['total_proper_pair_occurrences'])
print('B comparative:',r['B_comparative_passes'],'/',r['B_comparative_total'],r['B_comparative'])
print('Full native author Right vs T controlled context omission (descriptive):',r['full_Right_vs_controlled_T_context_difference_reporting_only'])
""")
md('## Actual source qualification: source parent-frame scope and real prior contact')
code("""for x in r['source_qualification']['channel_pair_metadata']: print(x)
print(r['source_exact_batched_subset_parity'])
for x in r['source_input_context_physics']['rows']:print(x['source_input_clip'],x['actual_proper_counts'])
""")
md('## Actual held angular/world precision and novel exact source-relative contacts')
code("display(Image(filename='actual-held-reflection-chart.png',width=1300))")
md('## Actual native ordinary source full Right (descriptive), controlled target T, static A, time-varying B')
code("display(Image(filename='actual-stock-board.jpg',width=1050))")
md(Path('archive-scope.md').read_text());nf.validate(nb);nf.write(nb,'experiment.ipynb');print('Executed reader cells',sum(x.cell_type=='code'for x in nb.cells))
