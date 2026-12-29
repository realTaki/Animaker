"""Create the one actual executed Q9/e26 current reader by readback, not refitting."""
from pathlib import Path
import os,nbformat as nbf
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
D=Path(__file__).resolve().parent;H=D/'handoff';os.chdir(H)
M=nbf.v4.new_markdown_cell;C=nbf.v4.new_code_cell
cells=[
M("""# Q9/e26 — How many measurements are sufficient for a native body shape prior?
**Actual source known body case, not another reconstruction of the whole body.** Original creator SiroinoWorks CC0 SiroinoSotai PC headless body, 8,421 physical vertices, 16,704T, native 60-joint rig/98 shape controls. Three real original author global keys (+1 stored endpoints) are acquired as the true target, and intentionally *not included* in the estimator's dictionary. Both dense A and sparse B see the same actual front/profile clay RGB pictures (simple bright-background pixel segmentation, no mesh-ID or hidden landmark oracle). They infer a native regional function class and eight bounded regional coefficients using only 28 original local keys. Actual sparse shape quality can be excellent, yet a discrete pixel fit and some held views do not establish physical local contacts or parameter uniqueness. The source is headless, camera gauge and background ideal, and this is same-source native shape transfer, not new-role/AI image generalization."""),
C("""import json,hashlib,numpy as np
from pathlib import Path
from PIL import Image as PILImage
from IPython.display import display,Image
from body_model import rgb_mask
from section_measurements import measured,stations,fixed_keys,residual
from section_support import observed_section_endpoints,bright_background_mask
P=Path('.')
load=lambda p:json.loads((P/p).read_text())
sha=lambda p:hashlib.sha256((P/p).read_bytes()).hexdigest()
q=load('results/source-qualification.json');ob=load('observations/observation-lock.json');f=load('results/candidate-freeze.json');ev=load('results/evaluation.json')
assert sha('protocol.md')==ob['protocolSHA']==f['protocolSHA']==ev['protocolSHA']
assert sha('observations/observation-lock.json')==f['observationLockSHA']
assert sha('results/candidate-freeze.json')==ev['candidateFreezeSHA']
assert sha('results/author-native-targets-receipt.json')==ev['authorTargetLockSHA']==ob['evaluatorPrivateAuthorLockSHA']
for line in (P/'source/prelock.sha256').read_text().splitlines():
    h,n=line.split(maxsplit=1);assert sha(n)==h
for n,h in ev['boards'].items():assert sha('results/'+n)==h
print('Exact original locks, author target receipt and actual boards matched.')
print('Actual original source FBX:',q['sourceRawFBXSHA'])
print('Native original T/V/morphs:',q['nativeT'],q['nativeV'],q['nativeSourceMorphCount'])
print('Known local native groups and branches:',q['regionalOrder'],q['branches'],q['localSourceKeyCount'])
print('Actual absent group functions:',q['actualSourceZeroKeys'])
print('Actual train camera:',q['nativeCamera'])
print('True author global shape functions excluded from fitter; exact private local-only prior hash:',q['localOnlySHA'])"""),
M("""## Observations obtainable from ordinary images
Held views are not generated before fit freeze; actual training image threshold mask is computed from RGB, not original mesh data. Use projected row min/max on positive front side and full profile, column min/max on exposed arm; median of three observed pixels. A dense 237 sampled stations, B sparse 26 stations where the neutral source and actual source are both visible. B 52 scalar endpoints vs A474, an 89.03% reduction. These are calibrated projected section measurements, not tape-measured anatomical circumferences or inferred hidden 3D landmarks."""),
C("""n=load('results/neutral-section-roster.json');neutral=n['actualNeutralMeasurementsPx'];count=0
for case,r in ob['actualSourceCases'].items():
    m=[]
    for y in (0,90):
        path=f'observations/{case}-{y}.png'
        assert sha(path)==r['views'][str(y)]['rgbSHA'];count+=1
        rgb=np.asarray(PILImage.open(P/path));z=bright_background_mask(rgb);assert np.array_equal(z,rgb_mask(rgb));m.append(z)
    obs=measured(*m,'A');assert obs==r['actualMeasuredEndpointsPx']
    for arm,k in [('A','qualifiedDenseKeys'),('B','qualifiedSparseKeys')]:
        assert fixed_keys(obs,neutral,arm)==r[k]
        print(case,arm,'measured stations/scalars',sum(map(len,r[k].values())),2*sum(map(len,r[k].values())))
print('All actual training RGB hashes and extracted native section endpoint rows exact:',count)
display(Image(filename='results/actual-sparse-measurement-board.jpg',width=920))"""),
M("""## Fixed same dictionary and bounded inference
Branch dictionaries have eight native regions, with absent controls explicitly zero (Medium hip, Large neck). Both arms choose among the same seven actual native local-prototype forward observations: neutral and grouped local sums at .5 and1 for each physique type; no actual global target in that bank. Fit same finite-raster Jacobian and bounded least-squares, same initial selection/regularizer, ≤147 paired calls. Acquisition knows author endpoints and is separate from method input. View/readout checks only here, after frozen fit."""),
C("""for c in f['actualCases']:
    target=ob['actualSourceCases'][c['case']]['actualMeasuredEndpointsPx']
    print(c['case'])
    for a in c['arms']:
        keys=a['actualStationRows']
        for bank in f['commonSevenActualForwardMeasurements']:
            x=residual(bank['measurements'],target,keys)
            y=next(k for k in a['bankAllScores'] if k['class']==bank['class'] and k['uniform']==bank['uniform'])
            assert float(x@x)==y['dataScore']
        x=residual(a['actualFinalMeasurementsPx'],target,keys)
        assert float(x@x)==a['finalDataObjective']
        assert a['fitPairedCalls']+a['sharedBankCharged']<=a['maxPairedCalls']
        print(a['arm'],a['class'],np.round(a['w'],4),'train data',a['finalDataObjective'],'paired calls',a['fitPairedCalls']+a['sharedBankCharged'],'rank',a['dataEffectiveRankRelative1e5'],'sec',round(a['elapsedSec'],2))
print('Shared actual bank rendered once (sec):',f['commonBankActualPhysicalRuntimeSec'])
s=load('results/source-observation-sensitivity.json')
for c in s['cases']:
    print(c['case'],[(a['arm'],a['actualNonzeroEndpointCount'],a['observationCount'],round(a['actualMaxChangeFromNeutralPx'],3),a['actualEffectiveModesNormalizedPoint1PxPerPoint1Coeff'],a['actualEffectiveModesNormalized1PxPerPoint1Coeff']) for a in c['arms']])"""),
M("""## Actual held source geometry, true author-basis representation floor
Evaluation after freeze, true target local floor optimized only as a diagnostic. A source prior can be immensely useful even if not exact: original native All_Slim is not perfectly reproduced by the grouped local dictionary (floor about .099mm), Medium/Large very close. No true floor control or target P is returned to the estimator. Both all-source and moved-source vertices measured; held -35,+35,-60,+60,+145 fixed cameras, held actual RGB source/candidate readback and common visible depth. These are source-correlated author endpoints, not unseen author models. Discrete pixel residual zero in both arms is not proof of exact geometry."""),
C("""for c in ev['actualCases']:
    print(c['case'],c['actualAuthorTarget']['actualAuthorGlobalKey'],'oracle floor',c['oracleRepresentationFloor']['best']['class'],round(c['oracleRepresentationFloor']['best']['trueRMS']['rmsMM'],6),'mm')
    for arm in ['A','B']:
        z=c['arms'][arm]
        print(arm,'RMS',round(z['trueRestGeometry']['rmsMM'],6),'held IoU',round(z['heldMeanIoU'],6),'held common depth',round(z['heldMeanDepthMAEMM'],6))
    for y,v in c['views'].items():
        for k,h in v['actualRGBSHA'].items():assert sha(f'results/held/{c["case"]}-{k}-{y}.png')==h
for key in ev['aggregate']['A']:
    if key!='gates':print(key,ev['aggregate']['A'][key],ev['aggregate']['B'][key])
print('Absolute gates A/B:',ev['aggregate']['A']['gates'],ev['aggregate']['B']['gates'])
print('Sparse comparative:',ev['relativeGates'])
display(Image(filename='results/actual-body-comparison.jpg',width=920))"""),
M("""## Actual source native animation diagnostic: preserve the underlying rig and strict source-relative contacts
One unchanged original standard GLB source copy, real native local weight arrays, original topology/UV/index/bind/source morphs/skin slots. Evaluate known actual author global weight overrides against inferred local weights at rest and the existing Combined_L half/full flex (previously authored diagnostic, not a captured movement). Source contains original physical contacts; exact new-source pair IDs are the primary physical gate, not zero prior contacts. Actual class/parameter static-fit and local native contact are separate outcomes."""),
C("""r=ev['actualNativeSourceReadback'];print('Native source readback',r)
for c in ev['actualCases']:
    for s,v in c['actualNativeStates'].items():
        print(c['case'],s,'source',v['source']['strictPairs'],'new A/B',*[len(v['arms'][a]['newStrictPairIDs']) for a in 'AB'])
reg=load('results/actual-native-contact-regions.json')
for c in reg['cases']:
    for a,v in c['regions'].items():
        print(c['case'],a,'new true native regions',{k:z['dominantNativeJointRegions']for k,z in v['actualNewPairRegionCounts'].items()})
display(Image(filename='results/actual-native-pose-comparison.jpg',width=940))
w=load('results/actual-hand-contact-witness.json')
assert w['actualEvaluationSHA']==sha('results/evaluation.json') and w['boardSHA']==sha('results/actual-hand-contact-witness.jpg')
print('Actual Medium hand rest novel pair IDs:',w['totalOriginalNovelStrictPairIDs'],'outline-marked subset',len(w['displayedSubsetPairIDs']))
display(Image(filename='results/actual-hand-contact-witness.jpg',width=960))"""),
M("""## Practical implication and limits
Very few calibrated measurements can drive a useful native starting body; for the actual medium shape, many local controls remain invisible at the chosen pixel resolution, so consult dense or dedicated local observation and run native physical checks (especially small articulations). The native shape function composition is a prior, not a unique physical solution. Ordinary high-contrast RGB segmentation here is directly obtainable without source part labels, but its assumptions do not match arbitrary AI film drift, clutter/backgrounds, unknown camera, individual body topology or garments. No confidence interval, whole-role/art, full animation or garment claim. The original source model is not redistributed."""),
C("""h=load('results/section-support-replay.json')
assert h['actualModuleSHA']==sha('section_support.py') and h['candidateFreezeSHA']==sha('results/candidate-freeze.json')
print('Post-freeze pure section-support helper:',h['actualRGBPairs'],'actual RGB pairs,',h['actualEndpointPairChecks'],'actual source/candidate endpoint checks all exact.',h['badArgumentGuards'],'invalid guards.')
print('No new fit/render for helper extraction. Raw creator source/candidate positions and assets are not packaged.')
print('Presentation recovery chronology:',load('source/evaluator-presentation-recovery.json')['scope'])"""),
]
shell=InteractiveShell.instance();n=0
for c in cells:
    if c.cell_type!='code':continue
    n+=1
    with capture_output(stdout=True,stderr=True,display=True) as cap:r=shell.run_cell(c.source,store_history=False)
    if not r.success:raise RuntimeError(f'cell {n}: {r.error_before_exec or r.error_in_exec}')
    c.execution_count=n;c.outputs=[]
    if cap.stdout:c.outputs.append(nbf.v4.new_output('stream',name='stdout',text=cap.stdout))
    if cap.stderr:c.outputs.append(nbf.v4.new_output('stream',name='stderr',text=cap.stderr))
    for x in cap.outputs:c.outputs.append(nbf.v4.new_output('display_data',data=x.data,metadata=x.metadata))
nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'},'language_info':{'name':'python','version':'3.14.4'},'animake_execution_scope':'Actual local IPython readback only, no new fit or rendering.'})
nbf.validate(nb);nbf.write(nb,H/'experiment.ipynb');print('Actual executed',n,'cells',sum(len(c.get('outputs',[])) for c in cells),'outputs')
