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
print(r['strict_verdict'],r['absolute_pass_count'],'/5',r['comparative_pass_count'],'/3')
print(r['absolute_gates'],r['comparative_gates'])
print('Actual source line metrics',r['actual_line_metrics'])
print('Held independent distal probes',r['actual_held_aggregate'])
print('Observation costs',r['source_observation_cost'])
print('Stock actual rows/max mm',r['actual_native_source_stock_raw_rows'],r['actual_native_source_stock_max_mm'])
""")
md('## Actual native source rigid material group and near-hinge qualification')
code("""q=json.loads(Path('source-qualification.json').read_text())
for x in q['groups']:print(x)
for x in q['actual_author_local_rotation_metadata_only']:print(x)
print(json.loads(Path('source-excitation.json').read_text()))
print('Effective conditioning:',r['B_conditioning'])
print('Overlapping LOO diagnostic:',r['B_loo_diagnostic'])
""")
md('## Actual held native source motion probe, no distal translation fed to prediction')
code("""e=json.loads(Path('evaluation.json').read_text())
for x in e['actual_held']:
 print(x['clip'],x['phase'],'RMS actual independent distal probes',[(a,x['arm'][a]['actual_independent_32_distal_probe_error_mm'])for a in 'AB'])
""")
code("display(Image(filename='actual-native-hinge-chart.png',width=1100))")
md('## Actual source original stock render with projected author and estimated hinge lines')
code("display(Image(filename='actual-native-hinge-board.jpg',width=780))")
md(Path('archive-scope.md').read_text());nf.validate(nb);nf.write(nb,'experiment.ipynb');print('Executed reader cells',sum(x.cell_type=='code'for x in nb.cells))
