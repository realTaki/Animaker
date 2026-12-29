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
print(r['status'])
print('Raw/mixed second weight >= .10',r['original_native_raw_V'],r['actual_mixed_second_weight_ge_1_tenth_raw_rows'])
print('Native authored sample count',r['actual_source_authored_sample_roster_n'])
print('Actual source maximum condition and minimum sigma',r['source_max_kappa2'],r['source_min_sigma'])
print('No inverse candidate/held/fit:',not any(r[k]for k in ['comparison_executed','candidate_created','held_evaluated']))
display(Image(filename='actual-native-source-condition.png',width=1100))
""")
nf.validate(nb);nf.write(nb,'experiment.ipynb');print('Executed saved-evidence code cell')
