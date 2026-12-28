import nbformat as n,contextlib,io,base64
from pathlib import Path
p=Path.cwd();nb=n.v4.new_notebook();md=n.v4.new_markdown_cell;code=n.v4.new_code_cell
nb.cells=[md('''# Pilot independent role reconstruction
**Actual editable full-character WIP; visual/physical reject.** Same input, independent authoring, previous full export used only as rendered comparator. Actual native model is not production accepted. No generated view treated as hidden 3D truth.'''),
code("""from pathlib import Path
import json
from collections import Counter
here=Path.cwd()
def read(f): return json.loads((here/f).read_text())
r=read('build-receipt.json'); s=read('stage-summary.json'); t=read('timeline.json')
print('start:',t['startUTC'])
print('candidate SHA:',r['sha256'],'bytes:',r['bytes'],'vertices:',r['V'],'triangles:',r['T'])
print('first complete GLB after',round(t['stages'][3]['elapsed_s'],2),'s; first exact visual',round(t['stages'][4]['elapsed_s'],2),'s')
print('final detailed capture after',round(t['wall_time_to_final_actual_visual_s'],2),'s; exclusive labor/queue unknown')
print('old triangles:',s['previous']['triangles'],'reduction:',round(100*(1-r['T']/s['previous']['triangles']),2),'%')
by=Counter()
for x in r['meshes']: by[x['part']]+=x['T']
print(dict(by))
"""),md('''## Actual same-camera design and previous-role comparison
Generated source cameras are nominal. Fixed vertical height and crown-centre registration; no width optimization. The new side silhouette and local modeling remain visibly weaker despite lower triangle count.'''),
code("""from IPython.display import display,Image
display(Image(filename='comparison.jpg',width=920))
for q in read('contour-comparison.json')['observations']:
 print(q['view'],round(q['previous_iou'],4),'→',round(q['rebuilt_iou'],4))
"""),md('''## Native actual visual topology and sampled motion
First row actual bald color; second true clay+wire; third whole-role clay+wire; fourth actual rest, Idle 1s, Walk 0.3s, Walk 0.9s at 35°. The ears, lower neck, coat and broad hair remain provisional. Native body rig is not a full motion/contact pass.'''),
code("""display(Image(filename='details.png',width=1000))
q=read('final2-qa.json');p=read('pose-readback-summary.json');z=read('posed-qa.json')
print('mesh count',len(q['parts']),'expected closed',sum(x['expectedClosed'] for x in q['parts']))
print('orientation/nonmanifold/degenerate:',*[sum(x[k] for x in q['parts']) for k in ('orientationBad','nonmanifold','degenerate')])
print('scoped strict-self primitives:',sum(x['strictSelf'] is not None for x in q['parts']),'contacts:',sum(x['strictSelf'] or 0 for x in q['parts']))
print('rest interlayer:',s['stages']['current']['strict_cross'])
print('native skinned meshes:',p['nativeSkinnedMeshes'],'joints:',p['actualJoints'],'rest max error m:',p['restPositionMaxError'])
for c in p['clips']: print(c['name'],c['duration'],'s',c['tracks'],'tracks; max actual vertex shift m:',max(x['maxShift_m'] for x in c['samples']))
for a in z['poses']: print(a['clip'],round(a['t'],3),'s',a['crossCount'],'scoped self:',sum(x['count'] for x in a['self']))
"""),md('''## Lessons
Semantic aperture cutting and independent crescent sections made real editable physical parts without a dense generic mesh. Appearance and contact are distinct gates. The head/neck/ear, shoulder and coat volume, and actual hair layer layout still need source-aware modeling. Large hand grid was a clear budget hotspot. No automatic production promotion. See README.md, source and frozen logs.''')]
# Execute actual reader code in one persistent local Python namespace; native Jupyter socket is blocked in this sandbox.
# Only display interception materializes actual IPython Image data, preserving exact image bytes.
ctx={}
import IPython.display as ip
original=ip.display
for i,c in enumerate(nb.cells):
 if c.cell_type!='code': continue
 outputs=[];stream=io.StringIO()
 def display_actual(o):
  if stream.getvalue():
   outputs.append(n.v4.new_output('stream',name='stdout',text=stream.getvalue()));stream.seek(0);stream.truncate(0)
  mime='image/'+o.format
  outputs.append(n.v4.new_output('display_data',data={mime:base64.b64encode(o.data).decode(),'text/plain':'Actual frozen image'},metadata={mime:{'width':o.width}}))
 ip.display=display_actual
 with contextlib.redirect_stdout(stream):exec(compile(c.source,'<reader-cell>','exec'),ctx,ctx)
 if stream.getvalue():outputs.append(n.v4.new_output('stream',name='stdout',text=stream.getvalue()))
 c.outputs=outputs;c.execution_count=sum(a.cell_type=='code'for a in nb.cells[:i+1])
ip.display=original
nb.metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'},'reader_execution':'All three code cells executed in a single local Python process; kernel sockets denied, exact image display captured from IPython object.'}
n.validate(nb);n.write(nb,'experiment.ipynb')
