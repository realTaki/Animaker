from pathlib import Path
import nbformat as nf
from nbclient import NotebookClient
import json
D=Path(__file__).resolve().parent/'handoff'
n=nf.v4.new_notebook(cells=[nf.v4.new_markdown_cell((D/'README.md').read_text()),nf.v4.new_code_cell("""import json
from pathlib import Path
from IPython.display import display, Image
r=json.loads(Path('qualification-result.json').read_text())
for q in r['qualification']:
    print(f\"{q['yaw_deg']} / {q['pitch_deg']}: {q['proper_projected_boundary_crossings']} rim crossings, {q['qualified_tangent_edges']}/{q['total_rim_edges']} observed tangents; chart={q['simple_chart_pass']}, support={q['tangent_support_pass']}\")
print(r['status'])
display(Image(filename='qualification-board.jpg'))""")])
# actual in-process IPython execution avoids blocked kernel sockets; use exact recorded outputs.
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
import os
old=os.getcwd();os.chdir(D);shell=InteractiveShell.instance()
with capture_output() as c:res=shell.run_cell(n.cells[1].source)
assert res.success;os.chdir(old)
outputs=[]
if c.stdout:outputs.append(nf.v4.new_output('stream',name='stdout',text=c.stdout))
if c.stderr:outputs.append(nf.v4.new_output('stream',name='stderr',text=c.stderr))
for o in c.outputs:outputs.append(nf.v4.new_output('display_data',data=o.data,metadata=o.metadata))
n.cells[1].outputs=outputs;n.cells[1].execution_count=1;n.metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}};nf.validate(n);nf.write(n,D/'experiment.ipynb')
