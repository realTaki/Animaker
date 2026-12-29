"""Execute source-safe evidence reader cells, no fit/render/metric re-evaluation."""
import json,base64,contextlib,io,uuid,platform
from pathlib import Path
cells=[];ns={}
def md(t):cells.append({'cell_type':'markdown','metadata':{},'id':uuid.uuid4().hex[:8],'source':t.splitlines(True)})
def code(src):
    outs=[];ss=io.StringIO()
    def display_jpg(filename):
        p=Path(filename);b=base64.b64encode(p.read_bytes()).decode()
        outs.append({'output_type':'display_data','metadata':{},'data':{'image/jpeg':b,'text/plain':f'actual saved image {p.name}'}})
    ns['display_jpg']=display_jpg
    with contextlib.redirect_stdout(ss):exec(compile(src,'<Q9/e100 reader>','exec'),ns,ns)
    if ss.getvalue():outs.insert(0,{'output_type':'stream','name':'stdout','text':ss.getvalue().splitlines(True)})
    cells.append({'cell_type':'code','execution_count':sum(c['cell_type']=='code' for c in cells)+1,'metadata':{},'id':uuid.uuid4().hex[:8],'source':src.splitlines(True),'outputs':outs})
md('# Q9/e100 — actual native posterior ankle/Achilles\nEqual 21 depth measurement budget, same 9 coefficients and native 46T chart. Both absolute4/8; B comparative3/5 reject. Source-visible acquisition placement is the only difference. Actual saved evidence reader; no new fit, no full body integration or pose claim.')
code("""import json,hashlib
from pathlib import Path
q=json.loads(Path('source-qualification.json').read_text())
r=json.loads(Path('evaluation.json').read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert q['qualified'] and sha('evaluation.json')=='6e60d06e41c4a1ac6051531c0608c73e2582bb0d1d62e43e9270c3d3c8fa1540'
print('source-only qualification:',sum(q['gates'].values()),'/',len(q['gates']))
print('own native source chart:',q['actual_native_chart'])
for a,x in q['arms'].items(): print(a,'actual selected y rows',x['rows_mm'],'common side curvature score',round(x['score'],6),'actual rays',len(x['actual_rays']))
""")
code("""for a,x in r['output'].items():
 print(a,x['pass_count'],'/',x['total_gates'],'absolute. Train/held48/feature16/other32 RMS mm:',*[round(y['rms'],6) for y in [x['train'],x['held_all'],x['held_high_curvature_row_neighbors'],x['held_other']]])
 print(' actual native area ratio',x['native']['area_ratio_min'],x['native']['area_ratio_max'],'reversals/overlaps',x['native']['source_facing_reverse_count'],x['native']['overlap']['pair_count'])
 print(' actual mask IoU:',[round(y['iou'],6) for y in x['actual_raster']])
print('comparative:',r['comparative_pass_count'],'/',r['comparative_total'],r['comparative'])
assert not r['strict_b_accept']
print('Actual same-face min-area witness:',json.loads(Path('area-witness.json').read_text())['shared_minimum_face'])
""")
code("display_jpg('actual-ankle-comparison-corrected.jpg')\n")
code("display_jpg('actual-ankle-all-views.jpg')\n")
code("""for fn in ['source-qualify.time','fit.time','evaluation.time','boards.time']:
 x=json.loads(Path(fn).read_text());print(fn,x['host'],round(x['wall_seconds'],3),'s',round(x['peak_rss_kib']/1024,2),'MiB')
print('No extra fitting or measurement by this reader.')
""")
p={'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':platform.python_version()},'animake_reader_execution':'Python stdlib compile/exec cells, actual saved evidence; no Jupyter kernel/nbformat installed'},'cells':cells}
Path('experiment.ipynb').write_text(json.dumps(p,ensure_ascii=False,indent=1)+'\n')
assert len([c for c in cells if c['cell_type']=='code'])==5 and sum(o['output_type']=='display_data' for c in cells if c['cell_type']=='code' for o in c['outputs'])==2
print('5 actual executed reader cells, 2 exact saved images.')
