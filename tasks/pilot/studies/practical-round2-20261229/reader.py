"""Build and execute the one practical reader using sealed actual source/evidence.
No model fitting, rerendering or modification to original experimental receipts."""
from pathlib import Path
import nbformat as nb
from nbclient import NotebookClient
H=Path(__file__).resolve().parent
md=nb.v4.new_markdown_cell;code=nb.v4.new_code_cell
cells=[
md("""# Pilot — practical modeling, round 2
**Actual role exercise · model WIP · visual and complete physical acceptance not reached.**

One source-conditioned rebuild from actual Pilot design/AI video, followed by a separately labeled prior-assisted hair control. The body uses the previous measured profile and garment functions (not the old body mesh). The head adapts an original CC0 native anime carrier, not a fresh image-to-head reconstruction. Only the later prior-assisted hair arms consume the previous actual Pilot geometry/atlas. We keep the production role unchanged and choose the better physical WIP, not an AAA claim.

All numerical results below read the actual frozen native output and standard-view receipts. The rendered pictures are genuine stock GLTFLoader output; source camera and pose remain approximate historical observations, not hidden 3D truth."""),
code("""from pathlib import Path
import json, hashlib, statistics
from IPython.display import display, Image
root=Path.cwd()
read=lambda n:json.loads((root/'receipts'/n).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
s=read('workflow-result.json'); t=read('timeline.json'); inputs=read('inputs.json')
print('Toolkit',inputs['exactToolkitCommit'],'|',len(inputs['actualReferences']),'actual source inputs |',len(inputs['sourceFrames']),'decoded real frames')
print('Launch:',t['rootLaunchUTC'],'First full export:',t['stageMarkers']['firstFullGLBUTC'])
print('First real full reload:',t['stageMarkers']['firstReloadedFullScreenshotUTC'])
print('Last actual evaluation:',t['lastActualEvaluationUTC'])
print('Inclusive wall time (min):',round(t['wallSecondsInclusiveLaunchToLastActualEvaluation']/60,2))
print('Compute/readback seconds are separately reported in receipts/timeline.json; overlaps and authoring/review are not exclusive measured labor.')
print('Selected WIP',s['actualStages'][3]['GLB']['sha256'])
def pic(name,width=1500):
    p=root/'figures'/name
    assert sha(p)==s['figures'][name]
    display(Image(filename=str(p),width=width))"""),
md("""## 1. True source observation and complete face carrier
Actual original bare-head film: known approximate front/oblique/profile/rear registration. One coherent broad width/depth field and explicit source semantic stations adapt the native PC mesh. Keep real ocular/ear/oral topology, preserve four named source morph deltas through the same transformation, and connect the ordered 28-point neck rim. Original source native skin itself has existing contacts. The actual source still resembles a more mature face than the candidate; this is a neutral carrier WIP."""),
code("""h=read('head-v3-receipt.json')
print('Original native carrier skin triangles:',h['nativeCarrierTriangles'])
print('Whole selected head components:',h['targetTriangles'],'triangles; source FBX SHA',h['sourceSHA'])
print('Measured source camera/scale:',h['sourceFrontReg'])
print('Tool: PCHIP width / sagittal anchors, source native UV, F(P+d)-F(P) morphs.')
pic('actual-bare-comparison.jpg')"""),
md("""## 2. Full role function reuse with measured density
The user wants reasonable triangles, not indiscriminate simplification. The old 311k-triangle presentation is a rendered comparator. Previous independent round-1 WIP 34,752T was contact/art rejected. Here the accepted prior body/garment construction functions regenerate the real role shape under three successively lower sampling choices. Boot source CSG returned empty sole; a compact source-contour support was created. An old combat prop is not included. Distinct motion/physical controls and donor source identity are disclosed."""),
code("""body=read('body-densities.json')
groups=list(body[-1]['triangles'])
print(f"{'native authoring group':61} {'initial':>8} {'second':>8} {'final':>8}")
for k in groups:
    print(f"{k:61} {body[0]['triangles'][k]:8,d} {body[1]['triangles'][k]:8,d} {body[2]['triangles'][k]:8,d}")
print('Total body pre-export triangles:',*[d['totalT'] for d in body])
print('Native role budgets and per-semantic categories:')
for r in s['actualStages']:
    a=r['GLB']; print(f"{r['stage']:20} {a['T']:7,d}T {a['V']:7,d}V {a['partCount']:3} parts  hair={r['semanticTriangleCounts'].get('hair',0):5,d}T")
pic('actual-full-comparison.jpg')"""),
md("""## 3. Paired source-informed hair sheets and one real movement repair
Named rails follow source-observed fringe limits and explicit inferred scalp support. The actual native paired-sheet helper preserves paired stations and selectively drops rows; where actual zero tip coordinates were one ULP apart, normalize the exact authored apex, not erase a geometric defect. In the image reference, hair has irregular layered ends; the initial independent outputs remained too regular. V3 replaced separate blue protrusions with actual inner-sheet coloration. Weight-only motion correction then changes a shared same-position spatial weight field and preserves every other byte of the real geometry."""),
code("""pic('actual-bust-comparison.jpg')
def st(name):return next(a for a in s['actualStages'] if a['stage']==name)
def pp(name,state):return next(a for a in st(name)['poses'] if a['state']==state)['categories']
print('Sampled actual rest + movements, garment crossings:')
for pose in ['Rest','HeadTurn0.5','HeadTurn1.5','Motion0.5','Motion1.5']:
    print(pose,pp('V3',pose)['hair-body-garment'],'→',pp('motion',pose)['hair-body-garment'])
m=read('motion-weight-receipt.json')
assert m['otherBINBytesExact'] and m['exactJSON']
print('Geometry exact; changed actual BIN weight/joint bytes:',m['differentBINBytes'])
print('Native field:',m['field'])
pic('actual-motion-comparison.jpg')"""),
md("""## 4. Source-specific art attempt: reject, no score-only promotion
A real local head/hair revision changes source-supported nose/cheek and rear tip/lower curve controls. The rear ends are somewhat less regular and the face slightly less juvenile, but the crown and temporal forms still read as a helmet, not the source. The whole art revision introduces new actual scalp and interhair contacts. Keep the independently verified motion geometry, rather than choose a visually similar revision by one contour number."""),
code("""print('Actual rest contact groups: motion vs art attempt')
for k in ['hair-head','hair-hair','hair-body-garment']:
    print(k,pp('motion','Rest')[k],'→',pp('art-rejected','Rest')[k])
pic('actual-art-comparison.jpg')"""),
md("""## 5. Alternative: real old source shape prior, not fresh reconstruction
The previous user-authorized dense Pilot hair is closer visually. Its actual native source geometry has 60 rectangular indexed charts and 16 small boundary wall charts. Identify true native chart topology from across coordinates and triangle adjacency, pair corresponding outer/inner grids, preserve actual authored pigment atlas UV1, choose retained source rows by geometric error, and share genuinely coincident boundary stations. The original under-support cap is a support only, not the source silhouette replacement; a source-only angular selection failure was explicitly fixed before emitting the sole prior-assisted candidate. Transfer only hair onto the exact same independent body/head/rig; upper host ray support and one coherent weight field bind it.

This is a meaningful practical **prior-assisted method control**, not proof that image-only modeling solved these shapes. Source old overlaps are genuine; raw triangle-pair counts across different densities and host geometry are not a matched causal effect."""),
code("""q=read('prior-assisted-receipt.json');sel=read('prior-hair-selection.json')
print('Actual native hair:',q['sourceHairT'],'→',q['selectedNativeHairT'],'T;',q['componentCount'],'paired pieces; whole role',q['fullCandidateT'],'T')
print('Hair reduction:',round(100*(1-q['selectedNativeHairT']/q['sourceHairT']),2),'%')
print('Cap support:',sel['sourceCapT'],'→',sel['selectedCapT'],'T; selected paired exact shared rail relationships:',sel['sourceExactSharedRailPairCount'])
print('Actual source atlas dimensions:',q['actualSourceTextureDimensions'],'same selected UV:',q['sourceAtlasUV1ExactSelected'])
print('Exact unrelated geometry:',q['nonHairPartCount'],'parts;',q['allNonHairIndexMorphRigAnimationExact'])
print('Separate native old dense source rest:',s['oldDenseNativeRest'])
print('Same reduced topology with old vs new host and physical seating:',s['reducedSourcePriorHostDiagnostics'])
pic('actual-prior-assisted-comparison.jpg')"""),
md("""## 6. One bounded native host correction and actual contact witnesses
The original prior-assisted true coat contact owners were four specific lower rear pieces. The cap's actual 116 scalp contacts motivated a paired source-ray radial support field; the four offending owners use one broad posterior spatial field based on actual fixed native posed rear coat support. All native UV/indices/weights and other role geometry remain exact. The physical correction is narrowly useful but increases independent interhair interference; persistent near-front temporal overlap and ear-edge shape fail. The witness overlay uses actual strict edge/triangle penetration points projected within 2 mm of opaque depth: it is diagnostic only, not a claim hidden interpenetration is safe."""),
code("""for pose in ['Rest','HeadTurn0.5','HeadTurn1.5','Motion0.5','Motion1.5']:
    a=pp('prior-assisted',pose);b=pp('prior-host-repair',pose)
    print(f"{pose:14}",'head',a['hair-head'],'→',b['hair-head'],'garment',a['hair-body-garment'],'→',b['hair-body-garment'],'interhair',a['hair-hair'],'→',b['hair-hair'])
rr=read('prior-host-repair-receipt.json')
assert rr['exactAllUVIndicesWeights']
print('Same triangle count',rr['sameT'],'true ray max cap demand mm',round(rr['capRayDemandMaxMM'],3),'posterior amplitudes mm',rr['posteriorAmpMM'])
for k in ['prior','repair']:
    r=s['nearFrontWitness'][k]['groups'];print(k,{a:(b['strictPairs'],b['nearFrontAnyOfSix']) for a,b in r.items()})
pic('actual-prior-repair-comparison.jpg')
pic('actual-prior-contact-visibility.jpg')
pic('actual-prior-motion-comparison.jpg')"""),
md("""## 7. Actual final comparison and disposition
Identical historical approximate source masks, fixed six camera registration. Whole body generated source arms-down pose differs from native rest. The dark-blue upper ROI is explicitly a visible-pigment proxy, not an exact hair semantic mask. Whole-contour averages and actual visual look are mixed; prior-assisted hair improves the source-like appearance but does not satisfy contact/identity gates. Preserve the better motion WIP and both prior method failures for later science-based repairs. The role remains a practical checkpoint."""),
code("""print(f"{'model':22} {'full IoU':>10} {'contour px':>12} {'core IoU':>10} {'hair proxy':>12}")
for k,v in s['actualSixViewMeans'].items():
    print(f"{k:22} {v.get('iou',0):10.4f} {v.get('symmetricContourMAEpx',0):12.4f} {v.get('fixedCoreROI_IoU',0):10.4f} {v.get('darkBlueVisibleHairProxyIoU','—'):>12}")
print('Disposition:',s['currentDisposition'])
print('Visible limits:',s['remainingArt'])
print('Original source tools (actual files):')
for name in ['body-build.mjs','source/head-build-v3.py','source/hair-build-v3.mjs','motion-weight-pass.py','prior-hair-select.py','prior-hair-export.py','prior-hair-host-repair.py','qa-native.py','viewer.mjs']:
    p=root/'code'/name;print(name,sha(p)[:16])
print('Reproduce actual principal chain: ./replay.sh EXACT_REPO DONOR_ARCHIVES NEW_WORKDIR [--art]')
print('Use receipts/inputs.json, timeline.json and full actual native receipts; no separate synthetic examples.')"""),
md("""## Next modeling question
The core unresolved deficiency is source-observed geometry and layer relationship, not insufficient density. Measure coherent actual source camera and semantic tip/temple/face landmarks with transparent uncertainty; distinguish curve control from real fixed native host contact and appearance. Prefer a verified source-supported draft with discrete parts and actual wire overlays, then test real native transitions. Do not continue tuning arbitrary cap offsets or use hidden source geometry as an image-only claim. See [README](README.md) for original source identities, exact replay and scope.""")
]
n=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.14.4'},'animake':{'singleReader':True,'currentRoleWIP':'2f42c32feb0562c929f972d9634cc75b6a90155dcb9e8071fdbaf9d7b7a571d9','scope':'read-only actual receipt/figure execution, model fitting not rerun'}})
NotebookClient(n,timeout=120,kernel_name='python3',resources={'metadata':{'path':str(H)}}).execute()
nb.write(n,H/'experiment.ipynb')
print('Executed',len([x for x in n.cells if x.cell_type=='code']),'code cells/',sum(len(x.get('outputs',[]))for x in n.cells),'outputs')
