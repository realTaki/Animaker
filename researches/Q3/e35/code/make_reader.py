from pathlib import Path
import os,base64,io,contextlib
import nbformat as n
from nbformat.v4 import new_notebook,new_markdown_cell as md,new_code_cell as code,new_output
os.chdir(Path(__file__).resolve().parent.parent)
nb=new_notebook(cells=[
md('# Q3/e35 · Actual native local UV-direction proxy\nSeparate owner2-only scope after original e34 STOP. Actual CC0 Akane source by minto_akayama ([release](https://booth.pm/ja/items/8861598)), original five actual unlit colors and full native context. Oracle visible owner, same RGB. Native local UV V projected signless line is a proxy, not semantic hair flow/3D. Aggregate reader executed in-process.'),
md('### Source-only qualification and unchanged observation scope\nThe selected owner has actual observed pigment input signal. No direction truth informed the narrow scope. Prior e34 STOP stands separately.'),
code('''import json
from pathlib import Path
q=json.loads(Path('qualification.json').read_text());r=json.loads(Path('result.json').read_text())
print('Native full context T:',r['source_native_scene_T'])
print('Five independent dev support counts:',q['view_shared_counts'],'total',q['shared_total'])
print('Development gates:',sum(q['gates'].values()),'/',len(q['gates']))
print('Held source PNG exact:',r['source_replay_verified'])
print('Held eligibility:',sum(r['held_qualification'].values()),'/',len(r['held_qualification']))
print('Safe observed pixels:',r['safe_observed_px'],'native-truth eligible:',r['native_truth_valid_px'])
print('Shared matched truth pixels:',r['shared_matched_px'])'''),
md('### Exact native held outcome\nA mask iso-distance tangent; B original pigment RGB structure tensor tangent, modulo180°. Identical matched comparison support; abstentions explicit.'),
code('''m=r['pooled_group_metrics']
for f in ['mean_deg','median_deg','p90_deg','within15_fraction']:
 print(f,m['matched']['A'][f], '→',m['matched']['B'][f])
print('Native truth-valid coverage A/B:',r['A_valid_truth_coverage'],r['B_valid_truth_coverage'])
print('View macro means:',r['view_macro_mean_deg'])
print('Primary gates:',r['primary_gates'])
print('Scope pass:',r['scope_pass'])'''),
code('from IPython.display import Image\nplot=Image(filename="actual-held-direction-metrics.png")\nplot'),
md('### Actual heterogeneous held results and independent fixed-lattice sensitivity'),
code('''for v in r['per_view']:
 a=v['groups']['matched']['A'];b=v['groups']['matched']['B']
 print(v['yaw_pitch'],'N',v['matched_px'],'mean A/B',a['mean_deg'],b['mean_deg'])
for group in ['lattice','dist10_16','dist16_24','dist24plus','bright_top25','other_luminance']:
 z=m[group];print(group,z['A']['n'],z['A']['mean_deg'],z['B']['mean_deg'])
print('Independent readback:',json.loads(Path('aggregate-audit.json').read_text()))
c=json.loads(Path('capture-receipt.json').read_text());p=json.loads(Path('prediction-receipt.json').read_text())
print('Capture seconds:',c['capture_seconds'],'estimator seconds total:',sum(x['elapsed_total_observation_and_prediction_s']for x in p['per_view']),'native held evaluator seconds:',r['elapsed_held_evaluation_s'])'''),
md('**Reject fixed pigment-only replacement despite actual B success on some views.** Micro mean and tail worsen, coverage14.0% below15% gate. View macro can improve (especially small41-pixel group), but does not outweigh the frozen primary result. Bright-intensity stratum is descriptive, not causality. No tuning, no selected-best view, no 3D or physical artist-flow inference.')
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
  c.outputs.append(new_output('display_data',data={'image/png':base64.b64encode(png).decode(),'text/plain':'Actual aggregate held metrics'},metadata={}))
n.validate(nb);n.write(nb,'experiment.ipynb');print('Actual code cells',i)
