"""Read-only in-process notebook cell execution (sandbox disallows local Jupyter sockets)."""
from pathlib import Path
import io,contextlib,base64,os
import nbformat as n
from nbformat.v4 import new_notebook,new_markdown_cell as md,new_code_cell as code,new_output
os.chdir(Path(__file__).resolve().parent.parent)
nb=new_notebook(cells=[
md('# Q9/e36 · Interpolate skin weights within known hair owners\nActual native missing-weight experiment. Bunny-Motherpecker by **motherpecker** ([source](https://hub.vroid.com/en/characters/7357700832670675910/models/5013753885218344539)). Original geometry, derived images, weights, and per-vertex data are private; only scalar evidence and original method code are here. Reader code was executed in-process; local Jupyter kernel sockets are blocked in this environment.'),
md('### Fixed observations and exact physical split\nKnown-owner is an oracle, not semantic or automatic segmentation. Both arms use the same donor native W, same bind, geometric inverse-distance KNN4, four influence pruning. Actual source geometry alone determines the stable held split/risk criterion. See [prospective protocol](protocol.md).'),
code('''import json
from pathlib import Path
r=json.loads(Path('result.json').read_text())
q=r['qualification']
print('Actual triangles:',q['original_indexed_T'],'| indexed vertices:',q['raw_selected_V'])
print('Physical points / owners:',q['physical_V'],q['physical_owners'])
print('Donors / held queries:',q['donor_N'],q['query_N'])
print('Geometry-only risk queries / owners:',q['risk_N'],q['risk_owners'])
print('Source Hair roots:',q['native_declared_hair_roots'],'| authored clips:',q['native_authored_animations'])
print('Qualification:',sum(q['gates'].values()),'/',len(q['gates']))'''),
md('### Actual withheld original W and unchanged native rig under four diagnostic poses\nSource W is ground truth only during evaluation, not query selection or interpolation.'),
code('''m=r['metrics']
for key,field,label in [
 ('weights_full_L1','mean','Full native W L1 mean'),('weights_risk_L1','mean','Risk native W L1 mean'),
 ('pooled_nonrest_pose_full_mm','rms','Full pooled pose RMS (mm)'),('pooled_nonrest_pose_risk_mm','rms','Risk pooled pose RMS (mm)'),
 ('pooled_nonrest_pose_risk_mm','p95','Risk pooled pose p95 (mm)'),('pooled_nonrest_pose_full_mm','max','Worst full pose error (mm)')]:
 print(f"{label:35} {m['A'][key][field]:.6f} → {m['B'][key][field]:.6f}")
print('Primary:',sum(r['primary_gates'].values()),'/',len(r['primary_gates']))
print('Diagnostic:',sum(r['secondary_gates'].values()),'/',len(r['secondary_gates']))
print('Scope pass:',r['scope_pass'])'''),
code('from IPython.display import Image\nplot=Image(filename="actual-native-weight-errors.png")\nplot'),
md('### Source original bind and native pose readback'),
code('''for k,row in r['native_pose_diagnostics'].items():
 print(f"{k:14} native agreement {row['native_LBS_position_max_abs_error_m']:.3e}m, duplicate pose {row['native_duplicate_pose_max_abs_error_m']:.3e}m")
 print(f"  full RMS {row['A']['full_mm']['rms']:.6f} → {row['B']['full_mm']['rms']:.6f}mm")
print('Held target W duplicate max error:',r['native_source_held_duplicate_normalized_weight_max_error'])
print('Diagnostic source actual movement RMS (mm):',r['native_nonrest_movement_mm_full']['rms'])
print('Independent aggregate readback:',json.loads(Path('aggregate-audit.json').read_text()))'''),
md('### Non-uniform improvement and actual computational cost'),
code('''for g,c in r['query_error_direction_counts'].items():print(g,c)
print('Full owner means improved:',r['owner_improvement_full_L1_count'],'/',q['query_owners'])
print('Risk owner means improved:',r['owner_improvement_risk_L1_count'],'/',q['risk_owners'])
print('Source qualification seconds:',q['source_only_elapsed_s'])
print('One-shot interpolation A/B seconds:',r['candidate']['A']['elapsed_s'],r['candidate']['B']['elapsed_s'])
print('Donor source weights loading seconds:',r['candidate']['actual_donor_weight_loading_seconds'])
print('Held evaluator seconds:',r['time_evaluate_s'])'''),
md('**Interpretation:** actual known physical hair-piece ownership substantially reduces average and tail interpolation errors in this genuine one-source stress case, but 1,207 held weights worsen and B worst diagnostic pose error remains 29.16mm. It does not establish automatic ownership, actual spring dynamics, contact safety, cross-topology transfer, or full-rig acceptance. Verify actual remesh deformation independently.')
],metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'execution_provenance':'in-process Python; notebook socket unavailable, no re-fitting'})
ns={};i=0
for c in nb.cells:
 if c.cell_type!='code':continue
 i+=1;out=io.StringIO()
 with contextlib.redirect_stdout(out):
  exec(compile(c.source,f'<notebook cell {i}>','exec'),ns)
 c.execution_count=i;c.outputs=[]
 if out.getvalue():c.outputs.append(new_output('stream',name='stdout',text=out.getvalue()))
 if 'plot=Image' in c.source:
  b=ns['plot']._repr_png_()
  if isinstance(b,tuple):b=b[0]
  if isinstance(b,str):b=base64.b64decode(b)
  assert isinstance(b,bytes) and b[:8]==b'\x89PNG\r\n\x1a\n'
  c.outputs.append(new_output('display_data',data={'image/png':base64.b64encode(b).decode(),'text/plain':'Aggregate actual-result chart'},metadata={}))
n.validate(nb);n.write(nb,'experiment.ipynb')
print('Actual in-process code cells:',i,'inline image:',sum(o.output_type=='display_data'for c in nb.cells if c.cell_type=='code'for o in c.outputs))
