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
print(r['strict_verdict'],r['pass_count'],'/5',r['gates'])
print('Actual ordinary body max world mm',r['actual_max_ordinary_body_world_mm'])
print('Strict body/clothing IDs A/B',r['actual_ordinary_body_proper_A'],r['actual_ordinary_body_proper_B'],'new/lost',r['actual_ordinary_body_novel_B'],r['actual_ordinary_body_lost_B'])
print('Actual native stock',r['actual_stock'])
print('Native extra file bytes',r['native_file_extra_bytes'])
""")
md('## Actual source partial animation channels and prior ordinary body context')
code("""q=json.loads(Path('source-native-animation-metadata.json').read_text())
print(q['source_lower_clip'],q['lower_duration'],q['source_upper_clip'],q['upper_duration'])
for x in q['source_low_channels']:print(x['native_name'],x['path'],x['input_count'],x['raw_endpoint_exact'])
print('Actual full cycles',q['source_lower_full_cycles'],'partial s',q['final_source_lower_partial_s'],'portable keys',q['prospective_portable_lower_key_grid_count'])
d=json.loads(Path('source-body-scope.json').read_text());print('Actual ordinary body inherited source only',d['actual_body_only_source_dev_total'],d['source_same_predicate_parity'])
""")
md('## Actual held native samples and strict ordinary body/clothing pair identities')
code("""e=json.loads(Path('evaluation.json').read_text())
for x in e['held_rows']:
 print(x['label'],x['time'],'max body mm',x['actual_ordinary_body_all_raw_world_mm']['max'],'literal exact body identity',x['exact_body_world_and_indices_identical_reuse_proof'],x['actual_ordinary_body_exact_proper'])
""")
code("display(Image(filename='actual-held-layer-chart.png',width=1050))")
md('## Actual original source stock native runtime masks vs portable single clip')
code("display(Image(filename='actual-stock-layer-board.jpg',width=1000))")
md(Path('archive-scope.md').read_text());nf.validate(nb);nf.write(nb,'experiment.ipynb');print('Executed reader cells',sum(x.cell_type=='code'for x in nb.cells))
