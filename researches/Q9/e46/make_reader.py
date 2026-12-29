from pathlib import Path
import nbformat as nf
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
s=InteractiveShell.instance();nb=nf.v4.new_notebook(metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}})
def md(x):nb.cells.append(nf.v4.new_markdown_cell(x))
def code(x):
 c=nf.v4.new_code_cell(x);c.execution_count=1+sum(k.cell_type=='code'for k in nb.cells)
 with capture_output() as cap:run=s.run_cell(x,store_history=False)
 assert run.success,run.error_in_exec
 if cap.stdout:c.outputs.append(nf.v4.new_output('stream',name='stdout',text=cap.stdout))
 if cap.stderr:c.outputs.append(nf.v4.new_output('stream',name='stderr',text=cap.stderr))
 for o in cap.outputs:c.outputs.append(nf.v4.new_output('display_data',data=o.data,metadata=o.metadata))
 nb.cells.append(c)
md(Path('README.md').read_text())
code("""from pathlib import Path
import json
from IPython.display import display,Image
r=json.loads(Path('RESULT.json').read_text())
print(r['status'])
for s in r['sleeve_stages']:
 print(s['stage'],'A/B full source rank hist',s['A_rank_hist'],s['B_rank_hist'])
 print('Actual full context visible per view',s['actual_visible_markers_per_view'],'Common',s['common_visible_physical_ids'])
 if 'prelocked_gate' in s:print('Prelocked',s['prelocked_gate'])
""")
md('### Original five source view/pose combinations — common visibility 0')
code("display(Image(filename='source-visible-marker-board.jpg',width=1100))")
md('### Single authorized source-only acquisition amendment — common visibility 1')
code("display(Image(filename='amendment/source-visible-marker-board.jpg',width=1100))")
md(Path('archive-scope.md').read_text());nf.validate(nb);nf.write(nb,'experiment.ipynb');print('Executed reader cells',sum(x.cell_type=='code'for x in nb.cells))
