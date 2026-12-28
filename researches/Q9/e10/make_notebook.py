"""Single maintained executed notebook, all current source/result links."""
from pathlib import Path
import json,hashlib,nbformat as nb
from nbclient import NotebookClient
R=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 cfg=json.loads((R/'config.json').read_text());z=json.loads((R/'evaluation/result.json').read_text())
 m=nb.v4.new_markdown_cell;c=nb.v4.new_code_cell
 cells=[
 m("# Q9/e10 — Native Willow layered secondary contact\n\n**Actual role fixture, not final artwork.** The original editable R49 rig already moves the cloth and hair. This study keeps the model and authored motion exactly fixed while testing a bounded, rest-relative contact projection. It is not a Blender/FEM cloth or general hair simulation comparison.\n\n**Question:** Can a small secondary correction reduce dynamic free-lock interpenetration without introducing new physical contacts, changing root attachment, or stopping genuine hair motion?"),
 m("## 1 · Frozen design and actual source\n\n[Protocol](protocol.md) · [Configuration](config.json) · [Original preregistration](prereg-initial.sha256) · [Final preregistration](prereg.sha256) · [Pre-held checks](preheld.sha256).\n\nThe same original 215 animated native meshes and 198 joints; 17 actual chain-bound closed locks, 85 native hair joints; the cloth keeps its own existing spring motion. The native 120 Hz source was compared against all 151 × 200 ordinary GLB animation tracks. Native r179 exporter normal canonicalization on six boot folds and the deterministic 2400-point resource cap were pre-fit compatibility fixes, before candidate/held data. One pre-held naming-only decoration classification repair changed no geometry, pair roster or primary/critical gate. All repairs and reversible diffs are archived."),
 c("""from pathlib import Path
import json,hashlib
root=Path.cwd()
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for line in (root/'preheld.sha256').read_text().splitlines():
    digest,path=line.split('  ',1)
    assert sha(root/path)==digest,path
cfg=json.loads((root/'config.json').read_text())
prefit=json.loads((root/'fit/native-verification.json').read_text())
fit=json.loads((root/'fit/freeze.json').read_text())
readback=json.loads((root/'actual/readback.json').read_text())
result=json.loads((root/'evaluation/result.json').read_text())
assert sha(root/'fit/freeze.json')==result['fit_freeze_sha256']==readback['candidate_freeze_sha256']
assert sha(root/'actual/readback.json')==result['readback_sha256']
print('Actual original GLB:',cfg['source_sha256'])
print('Native attribute/index and clip verification:',prefit['native_source_validation'])
print('Actual native keyframe scalar max differences:',prefit['max_quaternion_component_sign_equiv'],prefit['max_translation_m'])
print('Actual mesh roster:',result['actual_meshes'],'meshes;',result['actual_vertices'],'vertices;',result['actual_triangles'],'triangles')
print('Held frames at 30 Hz:',cfg['held_frame_30hz'])
print('Fixed proxy counts:',fit['proxy_count'],fit['segment_pairs'],fit['garment_constraints'])"""),
 m("## 2 · Matched method\n\n**A:** original native damped spring output, including cloth, hair and actual authored body. **B:** same output plus four unilateral position projection sweeps on existing hair-chain directions. For actual rest-derived capsules and fixed carried garment samples, enforce d_current >= min(d_rest, r_a+r_b) - 0.0005 m; hard root/kinematic garment, restore exact segment lengths and cap relative direction by 1°/3°. Head-relative residual half-life 1/60s. The reference overlap is retained as allowance, not assumed physically correct. All original source geometry and weighting stay fixed.\n\n[Actual projection source](projection.mjs) · [Native runtime and derivative GLB](simulate.ts) · [Ordinary loader physical readback](readback.mjs) · [Independent strict triangle evaluator](evaluate.py). The evaluator uses complete true deformed triangles, rather than counting capsule contacts as success. It excludes strict predicate coplanar/shared-index tangencies and is not continuous collision detection."),
 c("""for r in fit['conditions']:
    print(f"{r['wind']:+d} m/s | native A {r['timing_a_ms']/1000:.3f}s | additional B {r['timing_b_additional_ms']/1000:.3f}s | max correction {1000*r['max_correction_m']:.2f} mm | full deterministic repeat {r['exact_deterministic_replay']}")
    print('   A:',r['actual_A_sha256']); print('   B:',r['actual_B_sha256'])
print('All ordinary A/B original bytes outside selected clip tracks preserved:',
      all(r['geometry_material_and_other_clip_bytes_exact'] and r['only_selected_A_B_bytes_changed'] for r in readback['rows']))"""),
 m("## 3 · Actual held evaluation\n\nFor every one of the eight locked held times in each wind condition, the same complete actual physical meshes are loaded from the ordinary exported GLB and skinned by the standard loader. The primary sums positive dynamic free/free excess above each condition's rest count, per component pair. The reference rest overlaps are reported and not waived. Exact new triangle pair identities on head, apparel and self are independent rejection gates. Final frame 150 is an additional physical/settling guard and excluded from the primary sum."),
 c("""from IPython.display import display,Markdown
p=result['primary_positive_free_excess']
ratio=result['relative_reduction']
display(Markdown(f"**Actual primary:** {p['A']:,} → {p['B']:,} ({ratio*100:+.1f}% reduction) • **{result['passed']}/{result['total']} {result['decision'].upper()}**"))
print('Actual per-condition positive dynamic free-hair excess')
for r in fit['conditions']:
    rows=[x for x in result['rows'] if x['id']==r['id']]
    A=sum(x['A']['primary_dynamic_free_excess'] for x in rows)
    B=sum(x['B']['primary_dynamic_free_excess'] for x in rows)
    print(f"  {r['wind']:+d}m/s  {A:6d}  → {B:6d}")
print('New critical strict pair occurrences:',result['B_added_critical_exact_pairs'])
for g in result['gates']:
    print(('PASS 'if g['pass']else'FAIL ')+g['name']+': '+str(g['value']))"""),
 c("""from IPython.display import Image as InlineImage
board=json.loads((root/'actual-comparison.receipt.json').read_text())
assert board['actual_result_sha256']==sha(root/'evaluation/result.json')
assert board['actual_comparison_jpg_sha256']==sha(root/'actual-comparison.jpg')
display(InlineImage(filename=str(root/'actual-comparison.jpg')))"""),
 m("## 4 · Interpretation and reproduction\n\nThis is one actual animated character and one authored action under three native wind settings, not independent character or human/artist motion data. Read the primary reduction separately from whole-asset acceptance and exact new critical contacts. A partial positive does not justify unsupported always-on collision refinement. The fixed capsule/sphere solver is approximate for broad anisotropic ribbons. The only failed gate is seven occurrences of the identical Explicit low polygon head triangle 11813 × Front cheek lock -1 solid triangle 906, in the native soft Head/hair attachment band (longitudinal UV 0.357–0.375). That is a concrete future contact-protection hypothesis, not a tested fix. The bounded true ray-witness diagnostic at still-air frame 46 finds rear 145° near-depth 38/256→61/256; a smaller count can move remaining contacts closer to a visible surface. Maintain the independent physical gate and inspect actual rendered layers.\n\n[Actual result](evaluation/result.json) · [source and replay instructions](README.md) · [portable replay driver](replay.py). The figure uses fresh exact original ordinary GLB inputs. Source geometry, candidate binary GLBs, private full posed arrays and individual contact IDs are not duplicated into the experimental report; reproduce them from the exact original role file.")
 ]
 book=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}})
 out=NotebookClient(book,timeout=90,kernel_name='python3',resources={'metadata':{'path':str(R)}}).execute()
 nb.write(out,R/'experiment.ipynb')
 assert not [o for c in out.cells if c.cell_type=='code'for o in c.outputs if o.output_type=='error']
 print('executed',sum(c.cell_type=='code'for c in out.cells),'cells',sha(R/'experiment.ipynb'))
if __name__=='__main__':main()
