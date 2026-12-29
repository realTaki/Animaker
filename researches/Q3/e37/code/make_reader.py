from pathlib import Path
import os,base64,io,contextlib
import nbformat as n
from nbformat.v4 import new_notebook,new_markdown_cell as md,new_code_cell as code,new_output
os.chdir(Path(__file__).resolve().parent.parent)
nb=new_notebook(cells=[
md('# Q3/e37 · Adaptive asymmetric native width-function source qualification\nActual native Miry and Miku files under permitted private research, credited in README. Known-native chart/centerline arc oracle. This is source qualification only; no adaptive beta predictions or unknown original widths. Source raw and derived width curves private. Aggregate reader executed in-process.'),
md('## Frozen selection by actual native topology and arc before sparse widths\nFour per actual source. The intended adaptive single bump has endpoints plus p/q/amplitude; comparison with shape-preserving PCHIP has not been performed.'),
code('''import json
from pathlib import Path
r=json.loads(Path('result.json').read_text())
print('Source actual topology/eligible counts')
for k,v in r['sources'].items():print(k,v['topology_eligible'],'/',v['physical_owners'],'after exclusions',v['eligible_after_exclusion'],'ranks',v['selected_rank'])
print('Observed',sum(z['observed_count']for z in r['targets']),'hidden',sum(z['held_count']for z in r['targets']))
for z in r['targets']:print(z['source'],z['owner'],z['rings'],'rows',z['root_class_observed'],'max observed mm',round(z['observed_max_width_mm'],4))'''),
md('## Scope availability STOP\nOne observed source width too small and no flared source under the frozen rule. Actual observed variation alone cannot qualify intended diverse source scope.'),
code('''print('Source qualification:',sum(r['gates'].values()),'/',len(r['gates']))
for k,v in r['gates'].items():print(k,v)
print('Actual source qualified:',r['qualified'])
print('Hidden original widths read:',r['actual_hidden_target_widths_evaluated'])
print('Native source qualification seconds:',r['elapsed_s'])'''),
code('from IPython.display import Image\nplot=Image(filename="actual-source-qualification.png")\nplot'),
md('**No performance inference.** Original source qualification failed. Retain this exact STOP separate from prior fixed-template study; adaptive function family remains untested. Do not relax size or root class, replace targets, or evaluate withheld widths. A narrower separate cohort would require a new protocol.')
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
  c.outputs.append(new_output('display_data',data={'image/png':base64.b64encode(png).decode(),'text/plain':'Actual aggregate source qualification'},metadata={}))
n.validate(nb);n.write(nb,'experiment.ipynb');print('Executed aggregate cells',i)
