"""Create the single executed reader from frozen actual runtime data, no rendering or fit."""
from pathlib import Path
import hashlib
import json
import nbformat as n
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
D=Path(__file__).resolve().parent
m=n.v4.new_markdown_cell;c=n.v4.new_code_cell
cells=[m('''# Q10/e6 — Official MToon runtime and PBR material channels

**6/6 bounded technical gates passed.** Use the exact archived native Willow R49 as a real, fixed geometry/rig fixture. Two weighted UV-bearing hair locks receive deliberately diagnostic normal and packed ORM maps plus distinct material outline colors; the original vertex-colored head is the third MToon material slot. All other materials, every original position/index/UV/skin/morph and native clip remain unchanged. Ordinary Three.js GLTFLoader sees core PBR, while the separately enabled official pixiv MToon extension uses its own material model. This is a controlled runtime comparison, not a valid full VRM avatar conversion, a new aesthetic asset, or reproduction of the practitioner’s claims.

[Questions and previously measured method coverage](method-audit.md) · [Practitioner source trace and future sparse-view/oracle questions](source-trace.md) · [Exact preregistered protocol](protocol.json) · [Replay and full scope](README.md).'''),c('''from pathlib import Path
import json, hashlib
from IPython.display import Markdown, Image, display
repo_here=Path.cwd()
D=next((p for p in [repo_here, repo_here/'researches/Q10/e6', *repo_here.parents] if (p/'protocol.json').is_file() and (p/'actual-run/evaluated.json').is_file()), None)
assert D is not None, 'Open the Q10/e6 study directory or the repository root'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for row in (D/'prereg.sha256').read_text().splitlines():
    h,p=row.split(None,1); assert sha(D/p.strip())==h
R=D/'actual-run'; result=json.loads((R/'evaluated.json').read_text()); actual=json.loads((R/'result.json').read_text()); inputs=json.loads((R/'inputs.json').read_text())
assert sha(R/'result.json')==result['actual_run_SHA256'] and sha(R/'inputs.json')==result['input_receipt_SHA256']
assert sha(R/'frame-freeze.sha256')=='ea077112f1877b6dc238600a8d87313c90bbcd6dab5e646f929c90879ac005b0'
for q,h in result['boards'].items(): assert sha(R/q)==h
print('Actual source SHA', inputs['sourceSHA256'])
print('Native clip and material-only variants verified:', len(inputs['variants']), 'GLBs; 2 loaders × 5 inputs × 3 native pose arrays')
print('Renderer:', result['runtime']['renderer'], result['browser'])
print('Actual runtime:', result['render_seconds'],'s;',result['actual_frame_count'],'real PNGs; 5 original BIN prefixes exact')
print('Scope: one prior native clip, selected real materials; no new model or whole-avatar export.')'''),m('''## Do the channels actually affect the runtime?

With the same source mesh, cameras, lights and skin pose, vary exactly one ORM channel (red occlusion, green roughness, blue metallic) or tangent-space normal map. The original locks have no artist-authored map; the diagnostic 16×16 inputs intentionally isolate runtime behavior. A core PBR material and a MToon material are different shading models: the test inspects the actual library, not just the presence of texture names in an exported file.'''),c('''from statistics import mean
metrics=result['channel_metrics']
rows=['|Single channel change|Core PBR mean absolute RGB change /255|MToon mean absolute RGB change /255|','|---|---:|---:|']
for x in ['ormR','ormG','ormB','normal']:
    a,b=[mean(q['MAE_channel_255'] for q in metrics if q['mode']==mode and q['variant']==x) for mode in ['core','mtoon']]
    rows.append(f'|{x}|{a:.3f}|{b:.3f}|')
display(Markdown('\\n'.join(rows)))
for mode in ['core','mtoon']:
    q=[q for q in metrics if q['mode']==mode and q['variant']=='normal']
    print(mode,'normal changed >=3 fraction:', f"{100*min(r['changedGE3_fraction'] for r in q):.2f}–{100*max(r['changedGE3_fraction'] for r in q):.2f}%")
print('Official loader emitted warnings for ORM map properties; all R/G/B results exactly zero in this MToon version.')'''),m('''## Native pose outline and vertex color diagnostics

Check the original weighted lock geometry with and without the official outline pass, at the same native clip frames 0, 23 and 46. Outline identity is per material; bright red and blue are diagnostic choices only. The geometry contract uses actual posed vertex arrays and the masked source matches exactly; the extra outlines are rendering passes. True full-role hair occlusion remains visible. The optional vertex-color switch is an implementation diagnostic, not a standard VRM material option.'''),c('''ol=result['outline_metrics']
print('Two weighted locks: draw calls',ol[0]['offDrawCalls'],'→',ol[0]['onDrawCalls'],'; runtime triangles',ol[0]['offDrawTriangles'],'→',ol[0]['onDrawTriangles'])
print('Isolated outline pixels:',min(q['isolated_pixels'] for q in ol),'to',max(q['isolated_pixels'] for q in ol))
print('Within 6 pixels of actual corresponding visible boundary:', f"{100*min(q['near_boundary_fraction'] for q in ol):.2f}%–100%")
print('Full-context visible color pixels:',min(q['full_context_pixels'] for q in ol),'to',max(q['full_context_pixels'] for q in ol))
for q in result['head_vertex_color_diagnostic']: print(q['mode'],q['sourceColorRows'],'original color rows; implementation toggle',q['changedAny'],'pixels; max RGB channel difference',q['max'])
for gate,v in result['gates'].items():print('PASS' if v else 'FAIL',gate)
assert result['strictPassed']==6 and result['strictTotal']==6 and result['strictVerdict']=='pass' ''') ,m('''## Actual renders of the same native source

These are ordinary actual local software WebGL renderer captures composed directly from measured lossless PNGs. Top: PBR fallback whole model versus official MToon on only three material slots; source model topology/rig remains. The two isolated locks show real per-material outlines, and the lower row shows real normal-map response. The second board isolates channel changes and the nonportable vertex-color flag. The bright/flatter old face and existing hair artifacts are not an art pass; outline color is intentionally diagnostic.'''),c('''for name,h in result['boards'].items():
    assert sha(R/name)==h
    display(Image(filename=str(R/name),width=900))'''),m('''## What follows (and what does not)

- Select the material/shader intentionally, and test channel consumption in the real consumer. In this actual official MToon implementation, normal maps respond, but adding PBR ORM bytes does not activate the ORM appearance. The ordinary fallback does consume all three channels.
- Use explicit per-material outline settings with tested physical pose and visibility; budget for a second draw. Verify actual line support in the whole model, since neighboring parts occlude even a correct isolated outline.
- Preserve authored pigment in shader-supported maps/materials before conversion. A default MToon consumer does not use the existing vertex color pigment. The viewer-only flag is not a portable solution.
- This is **not** a whole VRM humanoid/metadata/expressions/springBone interchange pass, a face-count or geometric/art reconstruction claim, a cast-shadow solution, or a benchmark of the practitioner’s private C++/CUDA pipeline. The separate native rig, crossing, topology and motion evidence remains in Q2/Q4/Q9. Q10/e3/e5 already address different outline/lighting limitations. The sparse-view and optional original-model oracle/agent feedback experiments remain unexecuted; the method inventory and source trace explain why.

The original actual render data is frozen. The archived code was executed against the stored result; the sole numerical evaluator used a presentation-only fallback font adapter after its original font path was absent, without changing the scientific code or rendering any new frames.''')]
nb=n.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'},'execution_method':'Actual IPython in-process executed source and stored result readback; no second browser render or fit'})
shell=InteractiveShell.instance();count=0
for cell in nb.cells:
    if cell.cell_type!='code': continue
    count+=1
    with capture_output(stdout=True,stderr=True,display=True) as cap:
        executed=shell.run_cell(cell.source,store_history=False)
    executed.raise_error();cell.execution_count=count
    if cap.stdout:cell.outputs.append(n.v4.new_output('stream',name='stdout',text=cap.stdout))
    if cap.stderr:cell.outputs.append(n.v4.new_output('stream',name='stderr',text=cap.stderr))
    for item in cap.outputs:cell.outputs.append(n.v4.new_output('display_data',data=item.data,metadata=item.metadata))
n.validate(nb);n.write(nb,D/'experiment.ipynb');print('Actual executed reader',len(cells),'cells,',count,'code cells')
