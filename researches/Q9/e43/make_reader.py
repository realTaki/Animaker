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
md('## Input qualification and actual result (reader only)')
code("""import json
from pathlib import Path
from IPython.display import display,Image
R=json.loads(Path('RESULT.json').read_text())
Q=json.loads(Path('source-qualification.json').read_text())
S=json.loads(Path('source-owner-seed-support.json').read_text())
print('Actual physical vertices/triangles/cuff:',Q['actual_qualified_source_weldV'],Q['actual_qualified_source_T'],Q['actual_boundary_edges'])
print('Seed groups:',len(S['actual_source_seed_counts']),'each actual count >=10:',S['all17_seeded_ge10'])
for a,v in R['arms'].items():
    print(a,v['passed'],'/',v['total'],'actual held RMS mm',round(v['all_held_RMS_mm'],6),'novel proper occurrences',v['all_novel_source_pair_occurrences'])
    print(v['gates'])
print('Comparative',R['comparison_passed'], '/',R['comparison_total'],R['comparison'])
""")
md('## Actual native source poses and the source-relative physical failure')
code("""for r in R['actual_new_self_pair_anatomical_classification']:print(r)
print('All12 source-relative phase RMS improved:',R['all12_actual_states_improve'])
print('Absolute gain in mm:',R['actual_gain_RMS_mm'])
display(Image(filename='actual-contact-witness.jpg',width=1100))
""")
md('## Actual matching stock native ordinary/clay with original source in each triplet')
code("display(Image(filename='actual-stock-board.jpg',width=1100))")
md(Path('archive-scope.md').read_text())
nf.validate(nb);nf.write(nb,'experiment.ipynb');print('Executed reader cells',sum(c.cell_type=='code'for c in nb.cells))
