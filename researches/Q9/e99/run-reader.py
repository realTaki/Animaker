"""Actual saved-evidence notebook reader execution using Python stdlib; no fit/capture."""
import json,base64,contextlib,io,uuid,sys,platform
from pathlib import Path
cells=[]
ns={}
def md(text):cells.append({'cell_type':'markdown','metadata':{},'id':uuid.uuid4().hex[:8],'source':text.splitlines(True)})
def code(src):
    outputs=[];ss=io.StringIO()
    def display_jpg(filename):
        p=Path(filename);b=base64.b64encode(p.read_bytes()).decode()
        outputs.append({'output_type':'display_data','metadata':{},'data':{'image/jpeg':b,'text/plain':f'actual saved image {p.name}'}})
    ns['display_jpg']=display_jpg
    with contextlib.redirect_stdout(ss):exec(compile(src,'<Q9/e99 reader>','exec'),ns,ns)
    if ss.getvalue():outputs.insert(0,{'output_type':'stream','name':'stdout','text':ss.getvalue().splitlines(True)})
    cells.append({'cell_type':'code','execution_count':sum(c['cell_type']=='code' for c in cells)+1,'metadata':{},'id':uuid.uuid4().hex[:8],'source':src.splitlines(True),'outputs':outputs})
md('# Q9/e99 — native anterior knee chart\nActual CC0 SiroinoSotai PC source, same 21 measured depth rays, equal nine coefficients and native 49T source chart. B comparative rejects. This notebook reads saved exact evidence; no fit or capture, no body/skin/pose claim.')
code("""import json,hashlib
from pathlib import Path
qual=json.loads(Path('source-qualification.json').read_text())
result=json.loads(Path('evaluation.json').read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert qual['qualified']
print('Source-only qualification',sum(qual['gates'].values()),'/',len(qual['gates']))
print('Native graph:',qual['chart'])
print('Source license and native ancestry: exact prior actual CC0 body; see input-lineage.json')
print('Frozen result SHA',sha('evaluation.json'))
assert sha('evaluation.json')=='0a2f131dc4ac01eac92c5717b14c317b3e68d73a52c5e9c97be41a21467a6bd1'
""")
code("""for arm,x in result['output'].items():
 print(arm, x['pass_count'],'/',x['total_gates'],'absolute')
 print(' train/held/held gap/native vertex RMS mm:',*[round(v,6) for v in [x['train']['rms'],x['held_actual_ray']['rms'],x['held_bilateral_gap']['rms'],x['native']['native_vertex_error_mm']['rms']]])
 print(' native orientation/overlap',x['native']['source_facing_reverse_count'],x['native']['overlap']['pair_count'])
 print(' actual five mask IoUs:',[round(r['iou'],6) for r in x['actual_raster']])
print('B comparative:',result['comparative_pass_count'],'/',result['comparative_total'],result['comparative'])
print('B strict local comparison accepted:',result['strict_b_accept'])
assert result['comparative_pass_count']==2 and not result['strict_b_accept']
""")
code("display_jpg('actual-knee-comparison-corrected.jpg')\n")
code("display_jpg('actual-knee-all-views.jpg')\n")
code("""for fn in ['source-qualify.time','fit.time','evaluation.time','boards.time']:
 x=json.loads(Path(fn).read_text());print(fn,x['host'],round(x['wall_seconds'],3),'s',round(x['peak_rss_kib']/1024,2),'MiB')
print('No extra model fitting, source rendering or metric computation in this reader.')
""")
nb={'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':platform.python_version()},'animake_reader_execution':'actual Python stdlib compile/exec cell outputs, no Jupyter kernel/nbformat installed'},'cells':cells}
Path('experiment.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n')
assert len([c for c in cells if c['cell_type']=='code'])==5 and sum(o['output_type']=='display_data' for c in cells if c['cell_type']=='code' for o in c['outputs'])==2
print('5 actual reader cells; 2 exact saved image displays, no failures.')
