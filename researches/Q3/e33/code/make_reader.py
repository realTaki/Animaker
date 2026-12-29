"""Execute aggregate-only reader cells in process, no source/candidate generation."""
import os,base64,io,contextlib
from pathlib import Path
import nbformat as n
from nbformat.v4 import new_notebook,new_markdown_cell as md,new_code_cell as code,new_output
os.chdir(Path(__file__).resolve().parent.parent)
nb=new_notebook(cells=[
md('# Q3/e33 · Native visible longitudinal twist phase qualification\nActual Kimi hair source, creator [Toriss](https://hub.vroid.com/en/characters/7972506988434619525/models/6927143458482212705). Original/derived native images, geometry and coordinates private. This aggregate reader executes in-process (no local Jupyter sockets).'),
md('## Genuine native source geometry and fixed observation domain\nTarget is a real twisting thin independently closed 236T strand, 40 UV rows and three distinct stable physical rail vertices. Native complete context is unchanged; prior true source twist identifies an appropriate test case, not measurement of recovered phase. Oracle source UV labels can name a marker only if the actual source ray and quantized pixel prove visibility.'),
code('''import json
from pathlib import Path
r=json.loads(Path('result.json').read_text())
print('Native target T/V:',r['native_target_T'],r['native_target_V'])
print('All native context triangles:',r['native_complete_context_T'])
print('Native chart U levels / V rows / rail edges:',r['native_U_levels'],r['native_V_rows'],r['native_longitudinal_edges'])
print('Locked train cameras / candidate rows:',r['train_views'],r['training_station_candidates'])
print('Potential marker queries:',r['train_views']*r['native_marker_candidates'])'''),
md('## Strict source observability, not reconstruction\nIndividual actual visible markers triangulated from observed quantized pixels only. Complete measurements require the three named rails, not an inferred hidden cross section.'),
code('''print('Strict observed raw query outcomes:',r['observation_status_count'])
print('Qualified individual markers:',r['qualified_marker_count'],'/',r['native_marker_candidates'])
print('Complete / usable stations:',r['complete_stations'],r['usable_complete_stations'],'/',r['training_station_candidates'])
print('Partial stations:',r['partial_stations'])
print('Usable complete support by four longitude bins:',r['usable_complete_per_bin'])
print('Maximum internal supported gap:',r['maximum_internal_gap_rows'])
for k,v in r['gates'].items():print(k,v)'''),
code('from IPython.display import Image\nplot=Image(filename="actual-observation-availability.png")\nplot'),
md('## Exact STOP\n8/27 usable complete rows instead of12; first and second bins have zero complete rows instead of two each. No held capture or phase estimation, no A/B geometry, no isolated or hidden target substitution.'),
code('''print('Qualification checks:',sum(r['gates'].values()),'/',len(r['gates']))
print('Qualified:',r['qualified'],'candidate fit:',r['candidate_fit'],'held capture:',r['held_rendered'])
print('Reserved untouched held rows:',r['unobserved_held_station_rows'],'held camera views:',r['unrendered_held_views'])
print('Source qualification actual seconds:',r['actual_capture_calculation_s'])'''),
md('The lack of source observability on this full-context strand does **not** show that changing longitudinal phase is ineffective. The method difference remains untested. A genuinely different visible source or a separately registered isolated observation ceiling is necessary. See [exact preregistered protocol](protocol.md).')
],metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'execution_provenance':'in-process Python, archived aggregate only'})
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
  c.outputs.append(new_output('display_data',data={'image/png':base64.b64encode(png).decode(),'text/plain':'Aggregate actual native observability'},metadata={}))
n.validate(nb);n.write(nb,'experiment.ipynb')
print('Executed code cells',i)
