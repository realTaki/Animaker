from pathlib import Path
import nbformat as nbf
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
D=Path(__file__).resolve().parent;m=nbf.v4.new_markdown_cell;c=nbf.v4.new_code_cell
cells=[
m('# Q9/e38 | Actual native transform-equivalent influence folding\n**B7/7 conditional pass, A3/6 applicable reject.** Real CC0 Sick body/garment native subset, not generic synthesized data or source creator motion capture. Actual original Pilot authored rotation-only motion applied to known target native rig, helper local transformations fixed. No default/whole-role promotion.'),
c("""from pathlib import Path
import json
from IPython.display import Image,display
D=Path.cwd()
r=json.loads((D/'RESULT.json').read_text())
q=json.loads((D/'actual-mapped-matrix-qualification.json').read_text())
s=json.loads((D/'actual-stock-source-preflight.json').read_text())
print('Exact original native source',r['exact_source_sha256'])
print('Exact full8 common native T',r['common_native_full8_sha256'])
print('Original >1e-6 census:',r['earlier_census_threshold_gt_1e_6_rows'],'exact >0 source rows:',r['actual_weight_support_rows_exact_positive_gt4'])
for n,v in q['target_actual_owner_rows'].items():
    if v['actual_positive_gt4']: print(n,v['actual_positive_gt4'],v['actual_gt4_classes_after_group'])
print('Actual mapped native key/midpoint max skin matrix difference',r['actual_native_helper_matrix_max_abs_difference'])
print('Ordinary original native source actual stock first4 limitation:',json.dumps(s['parts'],indent=2))"""),
m('## Actual source and comparison\nT exact full-weight original body/cloth source with actual known anatomy motion applied. A normalized strongest four. B sums every original positive source weight by the prequalified transform-equivalent source native skeleton representative, then pads ≤4. Same four-slot native representation and actual source geometry/rig/pose; no source target weight fit. Source true 907 affected rows and all six actual owners.'),
c("""print(json.dumps(r['gates'],indent=2))
for k,z in r['actual_arms'].items():
    print(k,z)
print('Actual B RMS reduction fraction',r['actual_pooled_held_RMS_reduction_fraction'])
display(Image(filename='actual-metric-chart.png',width=1080))"""),
m('## Actual geometry and visual evidence\nTrue full8 source/reference T is CPU/native-reader actual geometry. Ordinary renderer T is a static actual posed P/N snapshot, A/B actual live native mapped motion. Matched fixed views. Real differences mostly small at full-body display size; original source contacts not art-certified.'),
c("""display(Image(filename='actual-technical-board.jpg',width=1150))
display(Image(filename='actual-stock-board.jpg',width=900))
print('Actual standard live source-native four-slot reader:',json.dumps(r['actual_stock_native_readback'],indent=2))"""),
m('## Scope and lesson\nAll32 actual held source pose states have 18,203 source proper pairs; B preserves every source pair ID and zero novel, A 866 novel. New class-sum route gives near-exact source P/N at same actual standard four-slot budget. This matters only if exact original matrices genuinely coincide over permitted motion. Do not fold independently animated cloth/skirt/spring/helper joints or arbitrary 5+ distinct classes. Original native binary prefix retained; file bytes not compressed. Full source initial clean geometry/physical simulation and human-preference remain outside scope. No additional candidate, no hidden source target fit. Reader actually executes frozen receipt readback and actual boards.')
]
nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}})
sh=InteractiveShell.instance();i=0
for cell in cells:
 if cell.cell_type!='code':continue
 i+=1
 with capture_output(stdout=True,stderr=True,display=True)as cap:z=sh.run_cell(cell.source,store_history=False)
 assert not z.error_before_exec and not z.error_in_exec
 cell.execution_count=i;cell.outputs=[]
 if cap.stdout:cell.outputs.append(nbf.v4.new_output('stream',name='stdout',text=cap.stdout))
 if cap.stderr:cell.outputs.append(nbf.v4.new_output('stream',name='stderr',text=cap.stderr))
 for x in cap.outputs:cell.outputs.append(nbf.v4.new_output('display_data',data=x.data,metadata=x.metadata))
nb.metadata['reader_execution']='Actual in-process IPython execution of frozen source/actual results and source-safe images only.'
p=D/'experiment.ipynb';nbf.write(nb,p);nbf.validate(nbf.read(p,as_version=4));print(i,'actual reader executed code cells')
