from pathlib import Path
import nbformat as nf
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
s=InteractiveShell.instance();nb=nf.v4.new_notebook(metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}})
def md(x):nb.cells.append(nf.v4.new_markdown_cell(x))
def co(x):
 c=nf.v4.new_code_cell(x);c.execution_count=1+sum(k.cell_type=='code'for k in nb.cells)
 with capture_output() as cap:r=s.run_cell(x,store_history=False)
 assert r.success,r.error_in_exec
 if cap.stdout:c.outputs.append(nf.v4.new_output('stream',name='stdout',text=cap.stdout))
 if cap.stderr:c.outputs.append(nf.v4.new_output('stream',name='stderr',text=cap.stderr))
 for o in cap.outputs:c.outputs.append(nf.v4.new_output('display_data',data=o.data,metadata=o.metadata))
 nb.cells.append(c)
md(Path('README.md').read_text())
co("""import json
from pathlib import Path
from IPython.display import display,Image
q=json.loads(Path('source-qualification.json').read_text());r=json.loads(Path('RESULT.json').read_text())
print('actual geometry-only source dev/held',q['actual_dev_material_census'],q['actual_held_material_census_metadata_only'])
print('actual discovered dev supports',r['actual_dev_assignment_count']);print(json.dumps(r['actual_held_material_truth'],indent=2))
""")
co("display(Image(filename='actual-native-owner-board.jpg',width=1100));display(Image(filename='actual-metric-chart.png',width=1100))")
co("print(json.dumps(r['actual_held_new_pose_aggregate'],indent=2));print('actual common124 same supported markers',r['common_correct_and_both_predictable_pure_held_material_count']);print(r['status'],r['strict_gate_count'],'/',r['strict_gate_total']);print(json.dumps(r['gates'],indent=2));print('actual stock source native marker parity max mm',r['actual_native_stock_marker_max_mm'])")
md(Path('archive-scope.md').read_text());nf.validate(nb);nf.write(nb,'experiment.ipynb');print('Executed reader cells',sum(x.cell_type=='code'for x in nb.cells))
