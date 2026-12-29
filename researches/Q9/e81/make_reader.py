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
print(r['absolute_full_result'])
for a,v in r['arms'].items():
 print(a,v['pass_count'],'/ 6',v['gates'])
 print('held wrist',v['held_wrist_error_mm'],'native source key maximum',v['source_key_task_audit']['wrist_mm']['max'])
print(r['comparative_pass_count'],'/ 2',r['comparative'])
print('Exact matched A vs B native contact:',r['B_vs_A_actual_proper_pairs'])
print('Native actual stock:',r['native_stock'])
""")
md('## Actual source qualification, anatomical dimensions and native full-scene physical context')
code("""q=json.loads(Path('source-qualification.json').read_text())
d=json.loads(Path('domain-qualification.json').read_text())
print('Source actual lengths mm',q['source_native_arm_lengths_mm'],'Target actual lengths mm',q['target_native_arm_lengths_mm'])
print('Input keys',d['source_exact_key_count'],'min circle mm',d['actual_input_source_key_min_target_circle_radius_mm'])
print('Source original target phase .25 inherited proper:',r['source_qualification_actual_original_Step_context_dev_inherited'])
for v in d['actual_target_native_affected_owners']:print(v['owner'],v['affected_raw_V'],v['affected_T'])
""")
md('## Actual independent held native interpolation and exact physical owner pairs')
code("""e=json.loads(Path('evaluation.json').read_text())
for x in e['rows']:
 print(x['label'],x['source_input_phase'],[(a,[(k,round(v['wrist_mm'],6)) for k,v in x['arm'][a]['wrist'].items()],x['arm'][a]['actual_pair_count']) for a in 'AB'],x['B_vs_A_actual_contacts'])
""")
code("display(Image(filename='actual-held-wrist-chart.png',width=1100))")
md('## Actual ordinary native render; original different-arm Step target context, matched A and B')
code("display(Image(filename='actual-stock-board.jpg',width=900))")
md(Path('archive-scope.md').read_text());nf.validate(nb);nf.write(nb,'experiment.ipynb');print('Executed reader cells',sum(x.cell_type=='code'for x in nb.cells))
