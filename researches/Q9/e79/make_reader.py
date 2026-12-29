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
print('actual local native source W design condition',q['actual_source_condition_quantiles']);print('actual true near-boundary source rows min≤.005',q['actual_qualified_rows_min_hidden_source_weight_le_005']);print('actual equality preclip negative rows',r['actual_A_preclip_negative_rows']);print('actual B active-support rows',r['actual_B_active_support_rows'])
""")
co("display(Image(filename='actual-metric-chart.png',width=1100));print(json.dumps(r['actual_true_native_held'],indent=2));print('same exact A/B full source proper identities',r['actual_A_B_same_exact_proper_pair_sets_per_held'])")
co("display(Image(filename='actual-stock-board.jpg',width=850));print(r['status'],r['strict_gate_count'],'/',r['strict_gate_total']);print(json.dumps(r['gates'],indent=2));print('native stock independent max world error mm',r['actual_native_stock_max_mm'])")
md(Path('archive-scope.md').read_text());nf.validate(nb);nf.write(nb,'experiment.ipynb');print('Executed reader cells',sum(x.cell_type=='code'for x in nb.cells))
