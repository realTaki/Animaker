from pathlib import Path
import os,base64,io,contextlib
import nbformat as n
from nbformat.v4 import new_notebook,new_markdown_cell as md,new_code_cell as code,new_output
os.chdir(Path(__file__).resolve().parent.parent)
nb=new_notebook(cells=[
md('# Q3/e36 · Actual native width-function library\nFour genuine native VRM source assets. Source exact original UV/rail and centerline arc shared as a known-native measurement oracle. Width estimation only, not 3D reconstruction. Source credits and terms in README. No original source or derived profile arrays public. Executed aggregate reader in-process.'),
md('## Actual developer source registry, then fresh target selection without native held widths\nThe frozen finite prototypes derive from actual native Pee and Bunny repeated templates; source independence not inferred for each strand.'),
code('''import json
from pathlib import Path
d=json.loads(Path('development-receipt.json').read_text());q=json.loads(Path('qualification-receipt.json').read_text());r=json.loads(Path('result.json').read_text());c=json.loads(Path('candidate-receipt.json').read_text())
print('Developer native profiles:',d['native_profile_count'],'gates',sum(d['gates'].values()),'/',len(d['gates']))
print('Prototype groups:',d['registry'],'rare excluded:',d['excluded_small_groups'])
print('Source chart qualification:',sum(q['gates'].values()),'/',len(q['gates']))
print('Fresh source target assets:',list(q['actual_target_source_sha256']))
print('Measured rows:',r['observed_rows'],'hidden original rows:',r['held_rows'])
print('Independent exact source observed-width readback:',r['exact_source_independent_observed_readback_mm'],'mm')'''),
md('## Actual frozen candidate outcome\nBoth methods same six measured widths and native arc. Strong general PCHIP is itself a function estimator. B finite library uses smaller edit dimensionality; not equal parameter count.'),
code('''for k in ['mean_mm','RMS_mm','P95_mm','max_mm']:
 print(k, r['metrics']['A']['all'][k], '→',r['metrics']['B']['all'][k])
print('Near-root/tip MAE:')
for g in ['near_root','near_tip']:print(g,r['metrics']['A'][g]['mean_mm'],r['metrics']['B'][g]['mean_mm'])
print('Piece normalized macro:',r['piece_macro_normalized_MAE'])
print('Per-source balanced:',r['source_macro_normalized_MAE'])
print('Gates:',r['primary_gates'],'scope',r['scope_pass'])'''),
code('from IPython.display import Image\nplot=Image(filename="actual-width-held-metrics.png")\nplot'),
md('## Per-piece result and actual editable controls/cost\nEvery sampled piece has higher held B error; both previous preset reuse and mismatch matter.'),
code('''for x in r['piece_rows']:
 print(x['source'],x['owner'],x['selected_family'],'held',x['held_count'],'MAE',round(x['A']['held']['mean_mm'],4),round(x['B']['held']['mean_mm'],4))
print('A continuous widths 6, B endpoints/amplitude 3 + one discrete family.')
print('Actual total fit A/B seconds:',sum(z['actual_A_seconds']for z in c['rows']),sum(z['actual_B_seconds']for z in c['rows']))
print('Actual native evaluator seconds:',r['actual_eval_seconds'])
print('Independent aggregate readback:',json.loads(Path('independent-aggregate.json').read_text()))'''),
md('**Reject finite fixed template replacement, not function thinking.** The general measured-width PCHIP is a compact fitted mathematical function, materially stronger in this actual native width-only test. Three source-observed developer family shapes and only one amplitude are too restrictive for these eight actual pieces, even with exact known native arc. No retuning, no held-profile selection, no 3D physical contact or art claim.')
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
  c.outputs.append(new_output('display_data',data={'image/png':base64.b64encode(png).decode(),'text/plain':'Actual aggregate held width metrics'},metadata={}))
n.validate(nb);n.write(nb,'experiment.ipynb');print('Actual reader code cells',i)
