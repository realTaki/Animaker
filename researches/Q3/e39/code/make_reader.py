from pathlib import Path
import os,base64,io,contextlib
import nbformat as n
from nbformat.v4 import new_notebook,new_markdown_cell as md,new_code_cell as code,new_output
os.chdir(Path(__file__).resolve().parent.parent)
nb=new_notebook(cells=[
md('# Q3/e39 · Actual tiny finite source cap to physical apex\nActual Kimi native original ([Toriss reference](https://hub.vroid.com/en/characters/7972506988434619525/models/6927143458482212705)) in permitted private scope. Raw/derived source VRM, visuals, geometry, weights, UV, indices and contact identities private. Aggregate scalar reader executed in-process.'),
md('## Source-only scope and actual native export\nFresh original closed hair owners33/65, genuinely tiny finite end rings, shared original normalized W exact, original UV/normal render duplicates retained. No generic mesh collapse.'),
code('''import json
from pathlib import Path
q=json.loads(Path('qualification-receipt.json').read_text());c=json.loads(Path('candidate-receipt.json').read_text());r=json.loads(Path('result.json').read_text())
print('Source global qualification',sum(q['source_gates'].values()),'/',len(q['source_gates']))
for z in q['owner_records']: print(z['owner'],'source gates',sum(z['gates'].values()),'/',len(z['gates']),'end width mm',z['native_end_width_mm'],'next ring gap',z['source_next_ring_gap_mm'])
print('Native cap candidate removed T:',c['removed_T'],'changed P rows:',c['changed_position_row_count'],'raw buffer count',c['raw_vertex_buffer_count_unchanged'])
print('Other native attribute arrays exact:',c['all_other_full_source_attribute_arrays_exact_count'],'primitives:',c['all_native_scene_primitives_checked_count'])
print('Unchanged nonlocal raw P and surviving raw I:',c['all_nonendpoint_raw_P_exact'],c['all_original_surviving_raw_indices_exact_order'])'''),
md('## Actual native local topology, conditioning and strict contacts\nA unchanged source; B only endpoint centroid physical apex, retaining UV/N/J/W splits, removing only local physically collapsed triangle faces. Source-relative strict face identities matter, not total alone.'),
code('''for p in r['actual_pose_results']:
 print(p['pose'],'strict pair count',p['A_strict_pairs'],'→',p['B_strict_pairs'],'new',p['new_strict_pairs'])
 for z in p['actual_owner_caps']:
  print(' ',z['owner'],'T',z['A_topology']['T'],'→',z['B_topology']['T'],'median q',z['A_incident_q']['median'],'→',z['B_fan_q']['median'],'new',z['new_contact_count']['all'])
  print('  native movement endpoint/next',z['source_diagnostic_endpoint_movement_mm'],z['source_diagnostic_next_ring_movement_mm'],'max displacement',z['actual_endpoint_max_displacement_mm'],'sample distance',z['surface']['bidirectional_max_mm'])
print('Gate summary',sum(r['primary_gates'].values()),'/',len(r['primary_gates']),r['primary_gates'])'''),
code('from IPython.display import Image\nplot=Image(filename="actual-apex-cap-metrics.png")\nplot'),
md('## Actual source geometry raster visibility and diagnostic-motion limits'),
code('''for v in r['actual_rest_geometry_views']:print(v['yaw_deg'],'A/B cap visible px',v['A_visible_incident_pixels'],v['B_visible_incident_pixels'],'clay changed px',v['ordinary_geometry_clay_different_px'],'silhouette XOR',v['silhouette_xor_px'])
print('Authored clips:',r['source_authored_clips'],'Diagnostic native turns:',r['native_diagnostic_pose_count'])
print('Independent scalar readback:',json.loads(Path('independent-aggregate.json').read_text()))
print('Actual native build/evaluation seconds:',c['actual_build_seconds'],r['elapsed_evaluation_seconds'])'''),
md('**Reject 6/8.** Topological apex and very small physical displacement succeed, but remaining long skinny fan triangles all low-quality and 11 novel external strict face-pair identities remain even though total counts drop. Hidden selected cap pixels absent across 8 source geometry views; no visual benefit or material shader acceptance. Actual hair root diagnostic turns move selected caps/next rings exactly0, actual head turn moves them; not dynamic hair simulation. A future next-ring treatment would be a separate proposed physical test, not another tweak to this candidate.')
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
  c.outputs.append(new_output('display_data',data={'image/png':base64.b64encode(png).decode(),'text/plain':'Actual aggregate local geometry results'},metadata={}))
n.validate(nb);n.write(nb,'experiment.ipynb');print('Actual reader cells',i)
