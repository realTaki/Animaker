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
    print(a,v['passes'],'/',v['total'],'mean held RMS mm',v['held_mean_RMS_mm'],'exact unchanged source pair occurrences',v['physical_exact_unchanged_source_pair_occurrences'])
    print(v['gates'])
print('B relative',r['B_comparative_passes'],'/',r['B_comparative_total'],r['comparative_B'])
print('Actual mean gain mm',r['B_relative_RMS_gain_mm'])
print('Actual topology identities',r['actual_topology_difference_reporting_only'])
""")
md('## Actual measured native held pose shape')
code("display(Image(filename='actual-held-surface-chart.png',width=1100))")
md('## Actual source and both native candidates, ordinary color and isolated wire')
code("display(Image(filename='actual-stock-board.jpg',width=1100))")
md(Path('archive-scope.md').read_text());nf.validate(nb);nf.write(nb,'experiment.ipynb');print('Executed reader cells',sum(x.cell_type=='code'for x in nb.cells))
