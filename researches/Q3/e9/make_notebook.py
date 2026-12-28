import nbformat as n
from nbclient import NotebookClient
from pathlib import Path
ROOT=Path(__file__).resolve().parent
nb=n.v4.new_notebook()
nb.cells=[
n.v4.new_markdown_cell("""# Q3/e9 — Editable groom control and reuse
**Phase I completed: 51/59 frozen gates, negative for universal native-shape replacement.**

Six actual original anime hair locks from Willow G42 and Manju R85. This is controlled **native mesh representation reuse**, not inverse construction from images, not professional art sign-off, and not a synthetic geometry study. The two-role fixtures have actual authored guides and ordinary GLB exports. Long native locks and small crown strays must preserve volume at multiple angles and remain controllable.

**A:** exact native direct mesh (evaluation upper bound). **B:** a flat guide card. **C:** a closed cubic paired-rail crescent. Both compact arms receive the same eight known indexed source stations and exact true endpoints; all other native sections and full physical context are separated for evaluation. Same per-lock native triangle cap; B is intentionally open and much cheaper in face count. B actively consumes 54 input coordinates; C 102. This compares representations at the same observation budget, not an identical number of active scalar DOF."""),
n.v4.new_code_cell("""from pathlib import Path
import json, hashlib, statistics as st
from IPython.display import display, Markdown, Image
P=Path.cwd()
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for line in (P/'prereg.sha256').read_text().splitlines():
    h,p=line.split('  ',1)
    assert sha(P/p)==h
r=json.loads((P/'run/evaluation/result.json').read_text())
f=json.loads((P/'run/candidate/freeze.json').read_text())
p=json.loads((P/'run/prepared.json').read_text())
assert sha(P/'run/candidate/freeze.json')==r['fit_freeze_sha256']
assert sha(P/'protocol.md')==r['protocol_sha256']
assert sha(P/'config.json')==r['config_sha256']
print('Frozen source manifest',sha(P/'prereg.sha256'))
print('Exact result',sha(P/'run/evaluation/result.json'))
print('Prepared observations',p['observation_sha'])
print('Candidate freeze',r['fit_freeze_sha256'])
print('Gate:',r['pass_count'],'/',r['gate_count'])
for role, z in p['roles'].items():
    print(role,'H',round(z['head_normalization_H'],6),'native fixtures',[(v['id'],v['nativeT'],v['observed_indices'],v['withheld_ring_count']) for v in z['locks']])"""),
n.v4.new_code_cell("""names=['W-long','W-central','W-cowlick','M-long','M-central','M-cowlick']
a=['|Actual native fixture|Flat B mean IoU|Closed C mean IoU|C RMS/H|B/C triangles|','|---|---:|---:|---:|---:|']
for k in names:
    b,c=[r['rows'][k+'/'+arm]['rest'] for arm in ['B','C']]
    a.append(f"|{k}|{b['mean_iou']:.4f}|{c['mean_iou']:.4f}|{c['surface_rms_H']:.6f}|{b['topology']['T']} / {c['topology']['T']}|")
display(Markdown('\\n'.join(a)))
for role,pre in [('Willow','W-'),('Manju','M-')]:
    v=[]
    for arm in ['B','C']:
        x=[r['rows'][k+'/'+arm]['rest'] for k in names if k.startswith(pre)]
        v.append((st.mean(z['mean_iou'] for z in x),st.mean(z['surface_rms_H'] for z in x)))
    print(f"{role} mean IoU {v[0][0]:.6f} → {v[1][0]:.6f}; mean RMS/H {v[0][1]:.6f} → {v[1][1]:.6f}")"""),
n.v4.new_code_cell("""# Actual ordinary stock GLB and source reference diagnostic, no regenerated illustration.
board=P/'run/actual-comparison.jpg'
br=json.loads((P/'run/board-receipt.json').read_text())
assert sha(board)==br['actual_board_sha256']
print('Actual board SHA',sha(board))
display(Image(filename=str(board)))"""),
n.v4.new_code_cell("""# Exact original context: selected locks tested against actual other native hair/head.
for role in ['Willow','Manju']:
    for phase in ['rest','edit']:
        v=[]
        for arm in ['A','B','C']:
            z=r['selected_context_contacts'][f'{role}/{arm}/{phase}']
            v.append((sum(t['count'] for t in z if t['kind']=='other_hair'),sum(t['count'] for t in z if t['kind']=='head')))
        print(role,phase,'A/B/C actual interclump/head',v)
print('Frozen failed gates:')
for g in r['gates']:
    if not g['pass']:
        print('-',g['gate'],g['values'])
print('All C tip and protected edits:',[(k,r['rows'][k+'/C']['target_tip_error_H'],r['rows'][k+'/C']['protected_proximal_edit_error_H']) for k in names])
print('Actual warm build+edit median ms:',[(s['id'],s['arm'],round(s['median_warm_ms'],3)) for s in f['rows']])"""),
n.v4.new_markdown_cell("""## Decision
Closed physical crescents are much preferable to flat cards for volume across off-axis views: the flat card disappears nearly edge-on on several real central and crown strands. However the absolute shape and reassembly test fails. Role means land at .8842 and .9235, with Willow long S-blade loss and three newly intersecting Willow categories (selected interclump 28→82). The thicker reconstruction has no new strict self/head counts; edit tip/proximal protection is exact by the declared analytic support. The discrete native WIP shape is not itself independently accepted art. The known actual source-style shape is the conversion target, not a new artistic target for the wearer. **Prefer more complete original controls where geometry is detailed, and retest actual inter-clump depth and head contact after compression; no automatic reuse default from eight stations.**

Related distinct studies: [Q3/e7](../e7/experiment.ipynb) tested compact representation of actual game hair; [Q3/e8 PR #12 at exact head](https://github.com/realTaki/animake/blob/4ef5f44d0c3a78be8b216f21065fdb18d6dc2ea9/researches/Q3/e8/README.md) tested entire sheet versus traced locks from a drawing, not native eight-station compression. E8 reports mixed outline and large crossings, with a builder-agent preference rather than independent human art. Phase II whole-donor transfer and native hair motion remain unmeasured."""),
n.v4.new_markdown_cell("""## Replay actual source and analysis
The role-source and native binaries already generated by their own authoring pipelines are external inputs. Exact source SHA identities are locked in config.json; see README.md for the explicit input paths and the Python replay.py command. It runs original prepare.py, fit.py, export.py, validate.mjs, evaluate.py, and compares scientific fields and ordinary actual GLBs. The only pre-fit input repair was excluding the 92 explicitly tagged decorative/outline Manju nodes (165 region=hair vs intended 73 physics); initial lock, exact repair and replay-equivalent partial files are documented. The report opens from frozen data without external sources, but the actual full evaluation can be replayed with the original local role sources. No weights, giant datasets, or raw unrelated assets are bundled."""),
n.v4.new_code_cell("""# Optional exact source replay in a fresh explicit output directory.
# Supply a JSON array of the README command-line path arguments in this environment variable.
import os, subprocess, sys
args=os.getenv('ANIMAKE_E9_REPLAY_ARGS_JSON')
if args:
    subprocess.run([sys.executable,'replay.py',*json.loads(args)],check=True)
else:
    print('Frozen report displayed. Optional exact original-source replay is documented in README.md.')""")
]
nb.metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3'}}
NotebookClient(nb,timeout=120,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}}).execute()
n.write(nb,ROOT/'experiment.ipynb')
print('executed',len(nb.cells),'cells,',sum(c.cell_type=='code'and c.get('execution_count')is not None for c in nb.cells),'code')
