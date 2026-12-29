from pathlib import Path
import os,base64,io,contextlib
import nbformat as n
from nbformat.v4 import new_notebook,new_markdown_cell as md,new_code_cell as code,new_output
os.chdir(Path(__file__).resolve().parent.parent)
nb=new_notebook(cells=[
md('# Q3/e38 · Actual native two-point taper adaptive beta\nIndependent fresh actual two-point measured cohort after e37 broader source qualification STOP; native original Miry/Miku sources credited in README, no raw or derived native curves/width arrays public. Known native arc/UV chart oracle, not image-to-3D. Aggregate-only executed reader in-process.'),
md('## Actual source screen and fresh measurement denominator\nNew exact physical chart owners, six measured native widths only across screening and selected cohort. Observed endpoint class is a ratio to measured max, never hidden max.'),
code('''import json
from pathlib import Path
q=json.loads(Path('qualification-receipt.json').read_text());r=json.loads(Path('result.json').read_text());c=json.loads(Path('candidate-receipt.json').read_text())
print('Actual candidate topology screens:',q['actual_screened_candidate_count'],'observed six-row measurements:',q['screened_six_input_width_measurements'])
for src,z in q['sources'].items():print(src,z['fresh_topology_after_exclusion'],'→',z['six_observed_screen_pass'],'eligible; ranks',z['selected_eligible_ranks'])
print('Input qualification:',sum(q['gates'].values()),'/',len(q['gates']))
print('Selected measured width rows:',r['observed_rows'],'untouched hidden rows:',r['held_rows'])
print('Exact sparse native source readback:',r['exact_source_independent_observed_readback_mm'])'''),
md('## Exact same held comparison\nBoth one-shot candidates same six original observed widths and native arc. A general PCHIP six widths; B adaptive beta five continuous values with 145 deterministic observed-only objective calls. One descriptive evaluator metadata amend preserved; source score/candidate unchanged.'),
code('''for k in ['mean_mm','RMS_mm','P95_mm','max_mm']:
 print(k,r['metrics']['A']['all'][k], '→',r['metrics']['B']['all'][k])
print('Near-root / near-tip MAE:')
for g in ['near_root','near_tip']:print(g,r['metrics']['A'][g]['mean_mm'],r['metrics']['B'][g]['mean_mm'])
print('Piece-normalized macro:',r['piece_macro_normalized_MAE'])
print('By source:',r['source_macro_normalized_MAE'])
print('Primary gates:',r['primary_gates'],'PASS?',r['scope_pass'])'''),
code('from IPython.display import Image\nplot=Image(filename="actual-held-adaptive-width.png")\nplot'),
md('## Actual target and compute differences'),
code('''for z in r['piece_rows']:
 print(z['source'],z['owner'],'held',z['held_count'],'A/B MAE',z['A']['held']['mean_mm'],z['B']['held']['mean_mm'])
print('B objective total:',sum(x['B_actual_objective_calls']for x in c['rows']))
print('Unique p/q per target:',[x['B_unique_pq']for x in c['rows']])
print('A/B candidate seconds:',sum(x['actual_A_seconds']for x in c['rows']),sum(x['actual_B_seconds']for x in c['rows']))
print('Native evaluator seconds:',r['actual_eval_seconds'])
print('Independent aggregate readback:',json.loads(Path('independent-aggregate.json').read_text()))'''),
md('**Strict 0/5 reject.** Positive single adaptive bump has smaller control dimension (5 versus6), some useful compactness, and one slight actual improvement, but held pooled/tail/endpoint errors worse. The general PCHIP is itself numerical function fitting, not a failure of that project philosophy. No image/geometry/semantic hair claim, no flared class applicability, no generalized population claim. No retuned fit or alternative width variants. Different e36/e38 native cohorts do not constitute a controlled adaptive-versus-fixed comparison.')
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
  c.outputs.append(new_output('display_data',data={'image/png':base64.b64encode(png).decode(),'text/plain':'Actual aggregate held results'},metadata={}))
n.validate(nb);n.write(nb,'experiment.ipynb');print('Actual aggregate reader cells',i)
