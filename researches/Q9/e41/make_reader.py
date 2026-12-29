"""Execute a lightweight saved-evidence reader, not the original geometry/raster pipeline."""
import base64,nbformat as nf
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
from pathlib import Path
s=InteractiveShell.instance()
nb=nf.v4.new_notebook(metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}})
def md(x):nb.cells.append(nf.v4.new_markdown_cell(x))
def code(x):
 c=nf.v4.new_code_cell(x);c.execution_count=1+sum(k.cell_type=='code' for k in nb.cells)
 with capture_output() as cap:run=s.run_cell(x,store_history=False)
 assert run.success,run.error_in_exec
 if cap.stdout:c.outputs.append(nf.v4.new_output('stream',name='stdout',text=cap.stdout))
 if cap.stderr:c.outputs.append(nf.v4.new_output('stream',name='stderr',text=cap.stderr))
 for out in cap.outputs:c.outputs.append(nf.v4.new_output('display_data',data=out.data,metadata=out.metadata))
 nb.cells.append(c)
md(Path('README.md').read_text())
md('## Frozen result and original exact representation')
code("""import json
from pathlib import Path
from IPython.display import display, Image
load=lambda p:json.loads(Path(p).read_text())
result=load('RESULT.json')
for role,r in result['roles'].items():
    assert r['passed']==r['total']==6
    print(f"{role}: {r['passed']}/{r['total']}  |  selected payload {r['selected_saving_percent']:.3f}% smaller  |  whole asset {r['full_file_saving_percent']:.3f}% smaller")
    print(f"  exact original accessor/morph raw arrays {r['all_original_accessor_raw_bit_exact']}/{r['all_original_morph_raw_bit_exact']}, unchanged source views {r['all_other_source_view_raw_exact']}")
    print('  gates:',', '.join(r['gates']))
""")
md('## Genuine original native readbacks and held camera pairs')
code("""s=load('stock-native-receipt.json')
cpu=load('actual-cpu-pose-normal-receipt.json')
for role, d in s['roles'].items():
    A,B=d['arms']['A'],d['arms']['B']
    assert all(x['A_sha']==x['B_sha'] and x['differentPixels']==0 and x['differentChannels']==0 for x in d['paired'])
    assert A['allMorphRawHashesMatch'] and B['allMorphRawHashesMatch']
    c=cpu[role]
    assert c['all_pose_P_I_exact'] and c['all_independent_pose_N_exact']
    print(role, len(B['actualStates']), 'states;', len(d['paired']), 'actual pairs exact;',
          'stock max paired mm',max(x['maxPairedABMm'] for x in B['actualStates']),
          'max CPU normal error',c['max_pose_N_error'])
    print('  decoded stock morph bytes',A['decodedTypedMorphBytes'],B['decodedTypedMorphBytes'])
    print('  sequential parse ms',round(A['parseMs'],1),round(B['parseMs'],1),'(not speed evidence)')
""")
md('## Selected actual native screenshots (the full 92 pairs are in the direct GL readback receipt)')
code("display(Image(filename='actual-stock-board.jpg',width=1050))")
md('## Scope and reproducible evidence custody\n'+Path('archive-scope.md').read_text())
nf.validate(nb);nf.write(nb,'experiment.ipynb')
print('Actual saved-evidence reader executed',sum(c.cell_type=='code' for c in nb.cells),'cells')
