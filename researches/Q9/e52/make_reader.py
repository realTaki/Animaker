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
print('Exact same candidate bytes:',r['native_A_B_exact_same_file'])
for a,v in r['arms'].items():
    print(a,v['passes'],'/',v['total'],'rows',v['native_stations'],'held correspondence RMS mm',v['held_mean_correspondence_RMS_mm'],'nearest triangle RMS (report only)',v['held_mean_one_way_nearest_triangle_RMS_mm_reporting_only'])
    print(v['gates'])
print('B comparative:',r['B_comparative_passes'],'/',r['B_comparative_total'],r['comparative_B'])
print('Original source proper contacts:',r['actual_original_source_proper_counts'])
""")
md('## Actual source chart qualification: genuine source mesh and native diagnostic curvature')
code("display(Image(filename='actual-source-ring-qualification.png',width=1100))")
md('## Actual new held diagnostic source-row discrepancy and supplemental true source point→triangle distances')
code("display(Image(filename='actual-held-distance-chart.png',width=1100))")
md('## Actual standard native source and both candidates: same camera ordinary diagnostic material and isolated wire')
code("display(Image(filename='actual-stock-board.jpg',width=1100))")
md(Path('archive-scope.md').read_text());nf.validate(nb);nf.write(nb,'experiment.ipynb');print('Executed reader cells',sum(x.cell_type=='code'for x in nb.cells))
