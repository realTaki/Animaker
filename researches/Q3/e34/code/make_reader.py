import os,base64,io,contextlib
from pathlib import Path
import nbformat as n
from nbformat.v4 import new_notebook,new_markdown_cell as md,new_code_cell as code,new_output
os.chdir(Path(__file__).resolve().parent.parent)
nb=new_notebook(cells=[
md('# Q3/e34 · Native pigment local longitudinal direction qualification\nActual CC0 Akane original unlit capture, [creator’s original release](https://booth.pm/ja/items/8861598). Whole native model context and all five original baseColor textures, actual oracle visible physical owner masks. Source geometry, textures and raw images are not distributed. Aggregate-only reader executed in-process.'),
md('## Exact source availability before orientation prediction\nTruth criterion would use actual native projected UV V differential to quantify a *local longitudinal proxy*, not semantic artist hair flow. The observed data qualify only if there is enough safe texture and distance gradient signal. No image orientation has been predicted.'),
code('''import json
from pathlib import Path
r=json.loads(Path('result.json').read_text())
print('Actual native color-rendered triangles:',r['actual_native_scene_T'])
print('Source-only unsigned magnitude qualification:',r['no_prediction_angles_or_native_truth_evaluated'])
print('Total shared eligible pixels:',r['shared_total'])
print('Owner signal:',r['shared_count_per_owner'])
print('Source camera signal:',r['view_shared_counts'])
for k,v in r['gates'].items():print(k,v)'''),
code('from IPython.display import Image\nplot=Image(filename="actual-source-signal.png")\nplot'),
md('## Observation support does not transfer across all owners'),
code('''for v in r['by_view']:
 print('Actual source camera',v['yaw_pitch'])
 for o in v['owners']:
  print(' owner',o['owner'],'visible',o['visible_px'],'safe',o['safe_px'],'A eligible',o['A_eligible_px'],'B eligible',o['B_eligible_px'],'shared',o['shared_eligible_px'])
print('Qualification:',sum(r['gates'].values()),'/',len(r['gates']),'pass',r['qualified'])
print('Qualification CPU seconds:',r['qualification_seconds'])'''),
md('**STOP.** The three-owner cohort lacks sufficient texture eligibility on owners13/14 despite 5,292 safe interior pixels. A/B orientation prediction, source UV-angle truth and all held views are absent. This does not demonstrate whether pigment supplies a correct direction on owner2. Prior weaker 6px scout signal did not carry through prospective 10px interior guard. See [exact protocol](protocol.md).')
],metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'execution_provenance':'in-process aggregate-only'})
ns={};i=0
for c in nb.cells:
 if c.cell_type!='code':continue
 i+=1;b=io.StringIO()
 with contextlib.redirect_stdout(b):exec(compile(c.source,f'<cell {i}>','exec'),ns)
 c.execution_count=i;c.outputs=[]
 if b.getvalue():c.outputs.append(new_output('stream',name='stdout',text=b.getvalue()))
 if 'plot=Image' in c.source:
  png=ns['plot']._repr_png_()
  if isinstance(png,tuple):png=png[0]
  if isinstance(png,str):png=base64.b64decode(png)
  assert png[:8]==b'\x89PNG\r\n\x1a\n'
  c.outputs.append(new_output('display_data',data={'image/png':base64.b64encode(png).decode(),'text/plain':'Actual aggregate source availability'},metadata={}))
n.validate(nb);n.write(nb,'experiment.ipynb')
print('Executed aggregate reader cells',i)
