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
print(r['verdict'],r['passes'],'/',r['total'])
print(r['gates'])
print('Original selected key count per channel',r['actual_native_original_keys_per_channel'],'; B',r['candidate_keys_per_channel'])
for arm in 'AB':
 print(arm,r['actual_velocity_metrics'][arm],r['actual_stock'][arm])
print('Novel actual source-relative pair occurrences',r['actual_all_owner_held_proper_pairs'])
""")
md('## Actual source native broadphase equivalent subset and full source-only physical qualification')
code("""p=r['actual_source_subset_broadphase_equivalence'];print(p)
for v in r['actual_source_full_context_qualification']['rows']:
 print(v['label'],v['actual_proper_counts'],'actual source full-context seconds',v['seconds'])
""")
md('## Actual velocity seam and physical held failure')
code("display(Image(filename='actual-seam-velocity-contact-chart.png',width=1300))")
md('## Native ordinary and close/clay source/candidate render from actual LoopRepeat')
code("display(Image(filename='actual-stock-board.jpg',width=1300))")
md(Path('archive-scope.md').read_text());nf.validate(nb);nf.write(nb,'experiment.ipynb');print('Executed reader cells',sum(x.cell_type=='code'for x in nb.cells))
