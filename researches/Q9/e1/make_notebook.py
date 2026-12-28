"""Create the single English current notebook, from already-frozen actual outcomes."""
import json,hashlib
from pathlib import Path
import nbformat as nbf
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
import os
P=Path(__file__).resolve().parent;out=P/'out';R=json.loads((out/'result.json').read_text());D=json.loads((out/'comparison.json').read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
# Preserve the actual raw timing repetitions and compact export receipts, not geometry arrays.
(out/'timing-samples.json').write_text(json.dumps({'comparison_sha256':sha(out/'comparison.json'),'timings':D['timings']},indent=2)+'\n')
receipt={'protocol_sha256':sha(P/'protocol.md'),'config_sha256':sha(P/'config.json'),'final_source_lock_sha256':sha(P/'prereg.sha256'),'baseline_mesh_receipt_sha256':sha(out/'baseline.json'),'comparison_mesh_receipt_sha256':sha(out/'comparison.json'),'roi_sha256':sha(out/'roi-frozen.json'),'result_sha256':sha(out/'result.json'),'timing_samples_sha256':sha(out/'timing-samples.json'),'analysis_jpeg_sha256':sha(P/'analysis.jpg'),'baseline_canonical_match':R['baseline_canonical_match'],'roundtrip':R['actual_GLTFLoader_roundtrip'],'note':'The historical source checkout is frozen; raw generated mesh receipts are local replay diagnostics. Wall-clock timings vary. Summarized readback evidence and original driver code are retained here.'}
(out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
cells=[]
md=lambda txt:cells.append(nbf.v4.new_markdown_cell(txt))
co=lambda txt:cells.append(nbf.v4.new_code_cell(txt.strip()))
md("""# Q9/e1 — Do existing geometry operators improve an actual anime modeling task?

**Scope.** Three already-authored Willow locks in the user's real character work: the spring cowlick, front cheek lock and long side curl. The same original, editable rail control pairs, clearance/frame generation and physical head-proportion map feed each operator. We test a concrete local revision and whole/held-view silhouette non-inferiority. This controlled **operator/workflow** study measures local geometry, rest/edit behavior and approximate source alignment on an experimental baseline. The earlier whole groom is a design work in progress: the crown reads as a broad helmet-like mass with sparse appended curled ends. The next meaningful artistic comparison starts from a coherent crown built out of overlapping major locks and a validated complete layered silhouette.

- **A:** original repository's sweptRibbonData.
- **B:** exact existing Three.js 0.179.1 [NURBSSurface](https://github.com/mrdoob/three.js/blob/r179/examples/jsm/curves/NURBSSurface.js), using derived rational ellipse controls; fixed end rings.
- **C:** exact isolated Three.js 0.185.0 [LoftGeometry](https://github.com/mrdoob/three.js/blob/r185/examples/jsm/geometries/LoftGeometry.js), tessellating the same sampled rings. Native UV/seam contract is tested separately from welded physical topology.

The current main repository organization is tasks/willow/; the experiment intentionally uses the **historical** pre-migration commit f3241a64be7dca9bb7a55d24f552c78a1258247c with scratch/willow/ to preserve exact authored controls and source hashes. The actual original AI-generated four-view sheet is already in the modeling task; no raw game model or extra source image is packaged. See [protocol.md](protocol.md), [tool-provenance.md](tool-provenance.md), [follow-on-tools.md](follow-on-tools.md), and the original executable drivers. Geometry arrays and GLBs can be regenerated in an isolated checkout; they are not duplicated in the research tree.""")
co("""from pathlib import Path
import hashlib, json, statistics as st
from IPython.display import display, Image
p = Path.cwd()
digest = lambda f: hashlib.sha256((p/f).read_bytes()).hexdigest()
r = json.loads((p/'out/result.json').read_text())
receipt = json.loads((p/'out/receipt.json').read_text())
for f,k in [('protocol.md','protocol_sha256'), ('config.json','config_sha256'), ('prereg.sha256','final_source_lock_sha256'), ('out/roi-frozen.json','roi_sha256'), ('out/result.json','result_sha256'), ('out/timing-samples.json','timing_samples_sha256'), ('analysis.jpg','analysis_jpeg_sha256')]:
    assert digest(f) == receipt[k], f
lineage = json.loads((p/'portable-source-lineage.json').read_text())['files']
for line in (p/'prereg.sha256').read_text().splitlines():
    h, fn = line.split(maxsplit=1)
    if fn.startswith('frozen-source/'):
        continue # external historical repository input; replay.sh verifies it
    portable = lineage.get(fn)
    if portable:
        assert portable['original_sha256'] == h, fn
        assert digest(fn) == portable['portable_sha256'], fn
    else:
        assert digest(fn) == h, fn
for fn, portable in lineage.items():
    assert digest(fn) == portable['portable_sha256'], fn
assert all(v['regeneratedVertexMaxM']==0 and v['indexExact'] for v in r['baseline_canonical_match'])
assert len(r['actual_GLTFLoader_roundtrip']) == 6 and all(v['exactPositionsAndIndices'] for v in r['actual_GLTFLoader_roundtrip'].values())
print('Verified notebook inputs, original source lock + explicit portable root mapping, 3 exact canonical baseline meshes and 6 ordinary GLTFLoader roundtrip receipts.')
print('Actual frozen result SHA-256:', receipt['result_sha256'])
print('Held for local operator change: nominal source oblique and back views (not novel character ground truth).')""")
md("""## Actual controlled source comparison

The displayed reference strip is from the actual Willow design. The candidate images come from ordinary geometric projections of the selected-lock replacement and frozen surrounding geometry. Solid clay intentionally omits ink, iris, animation and production material; the gold selected locks reveal the tested surfaces. The absolute outline error helps quantify the baseline's remaining shape discrepancy. The 113 pre-existing visible outline points contain only ten near enough to a baseline-owned selected lock to support the local metric.""")
co("""display(Image(filename=str(p/'analysis.jpg'), width=1100))""")
md("""## Preregistered result and actual mesh/edit costs

The source is a generated 2D four-view sheet; the contour check measures image agreement with nominal cameras. The nominal camera/crown registration and local ownership were fixed before alternatives ran. All arms have exactly the same independent authored control count and physical edit instruction. Evaluate fold/occlusion, actual intersections, edit locality and art quality alongside mean outline distance. The exact crossing gate counts strict transverse triangle-pair intersections; coplanar/tangent contacts and root overlaps are reported separately. The measured timings are paired warmed CPU operator-plus-glue rebuilds, not labor estimates.""")
co("""arms=list(r['meshes'])
raw=json.loads((p/'out/timing-samples.json').read_text())['timings']
for k,group in raw.items():
    for a,x in group.items():
        s=r['timing'][k][a]
        assert len(x['totalMs'])==len(x['operatorMs'])==11
        assert abs(st.median(x['totalMs'])-s['total_median_ms'])<1e-12
        assert abs(st.median(x['operatorMs'])-s['operator_median_ms'])<1e-12
print(f"{'Arm':<4} {'Rest all px':>12} {'Rest held px':>13} {'Local px':>9} {'Strict outside':>15} {'Self':>7} {'Median ms':>10}")
for a in arms:
    q=r['source_contour'][a]['rest']; g=[v for state in ['rest','edit'] for v in r['meshes'][a][state].values()]
    ms=st.median(x[a]['total_median_ms'] for x in r['timing'].values())
    print(f"{a:<4} {q['all_mean_px']:12.3f} {q['held_mean_px']:13.3f} {q['roi_mean_px']:9.3f} {sum(v['cross_outside'] for v in g):15d} {sum(v['self_strict_pairs'] for v in g):7d} {ms:10.3f}")
for a,g in r['gates'].items():
    failed=[k for k,v in g['gates'].items() if v is not True]
    print(chr(10)+f"{a}: {g['recommend']}; end-to-end ratio {g['median_total_rebuild_ratio']:.3f}x")
    print('  Failed/insufficient gates:', ', '.join(failed) or 'none')
    print('  Relative improvement:', {k:(None if v is None else round(100*v,2)) for k,v in g['relative_gain'].items()})
    print('  Old UV contract:', g['native_old_UV_compatible'], '; measured integration win:',g['actual_integration_gain_demonstrated'])""")
co("""# Actual per-lock rest topology, edit, and old semantic station-map compatibility.
for name in r['meshes']['A']['rest']:
    print(chr(10)+name)
    print('arm  V/T (rest)    welded edge boundary/nonmanifold; raw edge boundary   root drift mm; proximal RMS mm; target tip error mm; UV V error')
    for a in arms:
        m=r['meshes'][a]['rest'][name]; e=r['edit'][a][name]
        print(f"{a:<4} {m['V']:4d}/{m['T']:<4d}  {m['welded_edges']['boundary']:4d}/{m['welded_edges']['nonmanifold']:<4d} ; {m['raw_edges']['boundary']:4d}              {e['root_max_m']*1000:.4f} ; {e['proximal_rms_m']*1000:.4f} ; {e['tip_raw_abs_error_m']*1000:.4f} ; {m['old_uv_V_station_max_error']:.6f}")""")
md("""## Verdict and practical decision

**Both replacements rejected** under the unchanged rule: B passes 8/9 and C 7/9 gates. NURBS improves mean longitudinal tangent P95 by 54.3%, but introduces 80 strict self triangle pairs in the actual long rest lock, flattens the bend and increases proximal edit spill and existing ink displacement. Loft has exact side-ring positions and identical source contour, but changes native diagonal/cap triangulation, adds some real strict crossings and breaks the old V station/UV correspondence. Raw intentional seam duplicates are not cracks: position-welded topology stays closed. Strict outside counts sum directed selected-vs-context pairs across rest and edit, can double-count selected-selected pairs, and do not measure overlap volume. Same-index A/B also has new crossing identities although aggregate counts fall.

Prefer the incumbent for this matched representation. Use NURBS for controlled fairing with stable semantic sections and anchors; verify actual collision, authored volume, local edit and attachment. Use Loft to assemble correct rings with verified triangulation, caps and UV mapping. Both are geometry operators within a reference-to-model workflow; keep the current dependency for this task. See [README](README.md) for independent review.""")
md("""## Reproduce the actual experiment

The original scientific implementation is retained. The three portable entry points require an explicit source root; [the lineage](portable-source-lineage.json) binds their hashes to the frozen originals. On a fresh copy of this directory outside your working tree:

1. Restore the exact historical commit using a separate worktree and its pinned npm dependencies. Set ANIMAKER_REPO_ROOT to that historical checkout; the current task remains available for normal modeling.
2. Use Node 22.x, Python 3 with NumPy, SciPy and Pillow, and install the exact **isolated** optional package lock with npm ci --prefix loft185 --ignore-scripts --no-audit --no-fund. The main dependency is untouched.
3. Keep the archived result files intact. Use a fresh replay directory containing the original scripts, config, manifests and isolated package lock (omit out/ and generated analysis.jpg). Run PYTHON=/path/to/python bash replay.sh. The replay checks original role, reference and library source SHA-256, regenerates A and freezes baseline-only contour ROI, runs B and C, writes/reloads the six actual GLBs, evaluates the unchanged preregistered gates and makes the same diagnostic board. CPU rasterization can take several minutes. No learned weights, external asset service, GPU or paid API is required.
4. Timings/elapsed duration are machine dependent. Use the original raw timing repetitions as measurements on the original host and compare replayed scientific fields separately from wall-clock values and timestamp-dependent file hashes.

**Interpretation:** a geometry evaluator or tessellator operates on sections supplied by the artist/agent; this experiment tests replacing that operator while holding the actual controls fixed. Establish the complete layered groom and crown flow with ordinary visual acceptance first, then conduct a matched practical repair to assess reference interpretation, semantic editing, feedback and choice of representation, including Blender as an optional enhanced backend.""")
nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}})
# Execute the actual cells in IPython and capture stream/rich results into the notebook.
os.chdir(P)
sh=InteractiveShell.instance()
for i,cell in enumerate([c for c in nb.cells if c.cell_type=='code'],1):
    with capture_output(stdout=True,stderr=True,display=True) as cap:
        res=sh.run_cell(cell.source,store_history=True,silent=False)
    if not res.success:
        raise RuntimeError(f'Notebook cell {i} execution failed: {res.error_before_exec or res.error_in_exec}')
    outs=[]
    if cap.stdout:outs.append(nbf.v4.new_output('stream',name='stdout',text=cap.stdout))
    if cap.stderr:outs.append(nbf.v4.new_output('stream',name='stderr',text=cap.stderr))
    for output in cap.outputs:
        outs.append(nbf.v4.new_output('display_data',data=output.data,metadata=output.metadata))
    cell.outputs=outs
    cell.execution_count=i
nb.metadata.execution_environment={'executor':'IPython InteractiveShell (actual local cell execution, captured outputs)'}
nbf.write(nb,P/'experiment.ipynb')
print('Executed current notebook',sha(P/'experiment.ipynb'))
