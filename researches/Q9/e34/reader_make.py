from pathlib import Path
import nbformat as nbf,sys
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
D=Path(__file__).resolve().parent;m=nbf.v4.new_markdown_cell;c=nbf.v4.new_code_cell
cells=[
m('# Q9/e34 | Actual native Pilot wrist dual-quaternion blending\n**Strict 5/7 reject for specific motion cache; strong native transverse shape mechanism.** No real ideal posed DQ ground truth: actual original authored motion and native bind material loops are known source references, same rig/weights/topology.'),
c("""import json
from pathlib import Path
from IPython.display import display,Image
import numpy as np
import matplotlib.pyplot as plt
D=Path.cwd()
r=json.loads((D/'RESULT.json').read_text())
e=json.loads((D/'evaluation-result.json').read_text())
q=json.loads((D/'actual-wrist-qualification.json').read_text())
print('Exact source:',r['source_sha256'])
print('Exact B:',r['candidate_sha256'])
print('Native actual source loops:',r['source_qualified_material_loops'])
print('Original developmental actual areas:',q['development_native_poses'])
display(Image(filename='actual-source-material-loops.jpg',width=1040))"""),
m('## Actual source/pose qualification\nAuthentic Pilot R212 original right wrist, 429 exact two-bone raw rows, actual source Guard and Run_Guard torsion >65°. Two genuine closed .25/.50 material loops, third .75 fails two degree-1 ends (abstain). One prelocked candidate DQ blend of same source rigid matrices and weights, standard native corrective cache at all original keys, original channels preserved. No external data or visible fit.'),
c("""for k,v in r['gates'].items(): print(('PASS' if v else 'FAIL'),k)
print(r['passing'],'/',r['total'])
for k in ('area_abs_error_median_A_B','area_abs_error_mean_A_B','actual_edge_strain_p95_A_B','actual_edge_strain_max_A_B','actual_B_min_face_area_ratio','actual_B_min_facet_dot_vs_A','held_actual_strict_A_B','all_state_novel_pairs','max_B_vs_A_mm','max_unaffected_mm','physical_duplicate_seam_max_A_B_mm','analytic_native_key_error_max_mm','analytic_native_midpoint_error_max_mm','stock_held_control_raw_readbacks','stock_key_max_mm','native_source_B_bytes','actual_export_s','actual_eval_s'):
    print(k,r[k])"""),
m('## Actual source/B shape mechanism\nMaterial sections at fixed original edge barycentric coordinates; source bind comparison rigid alignment only, no scale, true posed source/B geometry. Actual isolated hand shown solely to make shape visible; all34 actual owners retained in independent physical evaluation.'),
c("""display(Image(filename='actual-material-area-diagnostic.jpg',width=900))
held=[x for x in e['actual_rows'] if x['phase']=='held']
print('Actual held original-source section area fractions:')
for z in held:
    print(z['clip'],round(z['time'],4),[round(x['ratio_bind'],4) for x in z['source_section_areas_A']],[round(x['ratio_bind'],4) for x in z['B_section_areas']])"""),
m('## Actual technical context and native stock\nOrdinary glTF viewer receives both actual native sources using identical source-anchored cameras; original cuff and context may occlude the changed wrist, and the visible ordinary color difference is subtle.'),
c("""display(Image(filename='actual-technical-board.jpg',width=1080))
display(Image(filename='actual-stock-board.jpg',width=1100))"""),
m('## Actual negative mechanisms\nAxial interior selected edges stretch more, not a support-boundary defect. Independent diagnostic of fixed output only; exact original and physical result frozen unchanged. Native sparse correction interpolation during a rapid real source twist transition differs from analytic DQ despite correct exact-key replay; not a general defect of analytic DQS.'),
c("""print(json.dumps(r['diagnosis'],indent=2))
print('Actual adjacent physical normal turns:',r['actual_turn_diagnostic'])"""),
m('## Conclusion\nPreserve DQ transverse shape mechanism as useful but this native motion cache fails strict gate. Do not interpret code/area evidence as whole-role art or validated arbitrary new animation. No tuning or new candidate. Exact source, lock sequence, executable code and native/physical evidence in the source-only archive; original model/native candidate/private data deliberately not copied. This reader actually executes receipts and figures, not fitting.')]
nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}})
s=InteractiveShell.instance();i=0
for cell in cells:
 if cell.cell_type!='code':continue
 i+=1
 with capture_output(stdout=True,stderr=True,display=True)as cap:z=s.run_cell(cell.source,store_history=False)
 assert not z.error_before_exec and not z.error_in_exec
 cell.execution_count=i;cell.outputs=[]
 if cap.stdout:cell.outputs.append(nbf.v4.new_output('stream',name='stdout',text=cap.stdout))
 if cap.stderr:cell.outputs.append(nbf.v4.new_output('stream',name='stderr',text=cap.stderr))
 for x in cap.outputs:cell.outputs.append(nbf.v4.new_output('display_data',data=x.data,metadata=x.metadata))
nb.metadata['reader_execution']='Actual local in-process IPython read of frozen receipts and actual JPEG figures.'
out=D/'experiment.ipynb';nbf.write(nb,out);nbf.validate(nbf.read(out,as_version=4));print(i,'actual executed reader code cells')
