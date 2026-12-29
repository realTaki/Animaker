"""Build and execute the one current publication reader, without fitting/rendering."""
from pathlib import Path
import os,nbformat as nbf
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
D=Path(__file__).resolve().parent;H=D/'handoff';os.chdir(H)
def M(s):return nbf.v4.new_markdown_cell(s)
def C(s):return nbf.v4.new_code_cell(s)
cells=[
M("""# Q2/e21 — Native shape function inverse: visible dimensions vs silhouette
**Scoped positive: same-source authored anterior identity controls.** Four original Sick v1.1 CC0 artist key endpoints, not four independent new people. MITUBASINA, [creator source](https://booth.pm/ja/items/8664885). Native posterior/neck boundaries are open, and selected actual 9,854T anatomical parts include native optics; no whole-head reconstruction. Known native source basis, same 5 signed coefficients, actual front/profile training observation and five new held camera views. No target coefficient/position access in fitting. Actual source-derived visible semantic masks are oracle-quality, not a validated automatic detector. This reader rechecks the immutable measured results and source observations; no refitting or re-rendering."""),
C("""import json, hashlib, numpy as np
from pathlib import Path
from PIL import Image as PILImage
from IPython.display import display, Image
from measurements import measure
from signed_family import grouped_measurement_residual
P=Path('.')
load=lambda p: json.loads((P/p).read_text())
sha=lambda p:hashlib.sha256((P/p).read_bytes()).hexdigest()
pr=load('results/native-identity-qualification.json')
ob=load('observations/observation-lock.json')
fit=load('results/candidate-freeze.json')
ev=load('results/evaluation.json')
truth=load('results/author-native-targets-receipt.json')
assert sha('protocol.md')==ob['actualProtocolSHA']==fit['protocolSHA']
assert sha('observations/observation-lock.json')==fit['sourceObservationLockSHA']
assert sha('results/candidate-freeze.json')==ev['actualCandidateFreezeSHA']
assert sha('results/author-native-targets-receipt.json')==ev['actualTrueAuthorTargetsLockSHA']
assert sha('source/evaluator-roi-lock.md')==ev['evaluatorROILockSHA']
for row in (P/'source/prelock.sha256').read_text().splitlines():
    h,f=row.split(maxsplit=1); assert sha(f)==h
for n,h in ev['boards'].items(): assert sha('results/'+n)==h
print('Exact protocol, candidate, hidden-author receipt, actual ROI and original evaluator boards verified.')
print('Main skin T/V:',pr['nativeSkinT'],pr['nativeSkinV'],'boundaries', [x[0] for x in pr['nativeSkinLoops']])
print('Original selected T:',pr['selectedT'],'source FBX:',pr['sourceFBXSHA'])
print('Actual training camera:',ob['fixedTrainCamera'],'five held yaws:',ob['fixedHeldYaw'])"""),
M("""## Training evidence
23 actual sparse outline dimensions: front upper/lower extent and row widths, profile anterior support. B adds 13 actual visible local measurements: paired iris separation/center/width/height, brow, nasal ink, mouth pigment, near iris and near lid. A profile far eye behind the open shell is explicitly **not** used. Same known source gauge, same objective and bank/solver; B has an extra separately normalized feature group. All eight RGB observations, their winning-component masks, and exact scalar readback are present."""),
C("""neutral=load('results/neutral-measurement-qualification.json')['neutralMeasurementsPx']
verified=0
for case,r in ob['actualSourceCases'].items():
    masks={}
    for y in (0,90):
        masks[y]={}
        for k,q in r['views'][str(y)].items():
            if k=='actualVisibleWinningAlphaUnder128': assert q==0; continue
            p=f'observations/{case}-{y}-{"rgb" if k=="rgbSHA" else k}.png'
            assert sha(p)==(q if k=='rgbSHA' else q['sha256']);verified+=1
            if k!='rgbSHA': masks[y][k]=np.asarray(PILImage.open(P/p))>0
    v=measure(masks[0],masks[90]);assert v==r['actualTrainSourceMeasurementsPx']
    groups=[[k for k in v if k.startswith(prefix) and v[k] is not None and neutral[k] is not None] for prefix in ('outline','semantic')]
    rms=[np.sqrt(np.mean([(v[k]-neutral[k])**2 for k in g])) for g in groups]
    print(case,'qualified rows:',*[len(g) for g in groups],f'outline/semantic RMS change from neutral = {rms[0]:.3f}/{rms[1]:.3f}px')
print('Actual training PNG SHA matched:',verified)
display(Image(filename='results/actual-source-measurement-board.jpg'))"""),
M("""## Same known native dictionary, same computation
The actual native paired deltas are evaluated as $P=P_0+\\sum_k[\\max(w_k,0)D_k^++\\max(-w_k,0)D_k^-]$, signed $w_k\\in[-1,1]$. Both methods use the exact same 21 physically rendered source probes (zero, five × four signed strengths), then the same bounded five-parameter BVLS update, .02 neutral prior and at most 165 paired render calls including bank. The actual target truth is loaded here only in the *reader*, after fit. Reproduce bank and final data objectives exactly using the post-freeze pure residual primitive. No target truth in fitter; no held tuning."""),
C("""for c in fit['cases']:
    z=truth[c['case']]
    target=ob['actualSourceCases'][c['case']]['actualTrainSourceMeasurementsPx']
    print();print(c['case'],z['actualNativeAuthorIdentityKey'],z['signedFamilyVector'])
    for a in c['arms']:
        keys=a['actualObservedDimensions'];n=a['actualOutlineRows'];groups=[keys[:n]]+([keys[n:]] if a['actualSemanticRows'] else [])
        for b in fit['common21PhysicalBankActualMeasures']:
            stored=next(q for q in a['allCommonProbeScores'] if q['family']==b['family'] and q['value']==b['value'])
            r=grouped_measurement_residual(b['measurementsPx'],target,groups,invalid=any(b['alpha'].values()))
            assert float(r@r)==stored['dataScore']
        r=grouped_measurement_residual(a['actualFinalTrainMeasuresPx'],target,groups,invalid=any(a['actualFinalTrainAlpha'].values()))
        assert float(r@r)==a['finalDataObjective']
        assert a['totalChargedCalls']<=165
        print(a['arm'],'estimated',np.round(a['w'],6),'margin',round(a['nextBestProbeMargin'],6),'data objective',a['finalDataObjective'],'calls',a['totalChargedCalls'],'sec',round(a['elapsedSec'],2))
print('Physically rendered shared dictionary time (s):',fit['commonPhysicalBankRuntimeSec'])"""),
M("""### The mechanism: observational null space
The actual eye-seat movement leaves all 23 measured outer contour coordinates unchanged. Both A and B have zero final pixel data objective, but A stays neutral, B recovers the real native lower eye seat. Numerical rank is a local actual source-forward finite-difference sensitivity proxy, not a statistical uncertainty interval. In particular, at 1px normalized change per .1 coefficient, neither arm has any effective mode; real noisy AI or manual annotations are not demonstrated."""),
C("""a,b=fit['cases'][-1]['arms']
target=ob['actualSourceCases']['case04']['actualTrainSourceMeasurementsPx']
for k in ['semantic.front.eyeCenterY','semantic.profile.nearIrisY','semantic.front.browCenterY','semantic.profile.nearLidY']:
    print(k, f"{target[k]-neutral[k]:+.3f}px")
for z in (a,b):
    q=z['neutralDataRank'];print(z['arm'], np.round(q['singularValues'],4),'rank',q['numericalRankRelative1e-5'],'effective .1px/1px per .1 coeff',q['effectiveRankPoint1PxAt0_1Coeff'],q['effectiveRank1PxAt0_1Coeff'])
display(Image(filename='results/actual-eye-seat-compact.jpg'))"""),
M("""## True 3D and new held five-angle evidence
Actual native P is evaluated after fit, by exact same-index source topology. Held depth only common winning visible actual anterior source region, not fabricated cap or rear evaluation. A and B absolute predeclared gates: mean signed MAE ≤.10, active error ≤.15, selected RMS≤.75mm, target-moved RMS≤1mm, held common anterior depth≤.75mm, zero novel selected/skin crossing identities in every evaluated native stress state. B relative improvements/noninferiority as prelocked; no automatic claim of aesthetically finished character."""),
C("""metrics=['signedCoefficientMAE','trueActiveSignedCoefficientError','selectedVertexRMSMM','allOriginalVertexRMSMM','trueTargetMovedVertexRMSMM','heldMeanCommonAnteriorDepthMAEMM','heldMeanPartialSourceMaskIoU','heldMeanVisibleSemanticMaskIoU','heldMeanVisibleSemanticCenterPxError']
print(f'{ "Mean actual metric":43s} {"Seed":>12s} {"A":>12s} {"B":>12s}')
for k in metrics:
    print(f'{k:43s} '+ ' '.join(f'{ev["aggregate"][n][k]:12.6g}' for n in ['Seed','A','B']))
for n in ('A','B'):
    g=ev['aggregate'][n]['gates']; print(n,sum(g.values()),'/',len(g),g)
print('B relative gates:',ev['relativeGates'])
for c in ev['actualCases']:
    print(c['case'],[(n,round(c['models'][n]['selectedVertexRMS']['rmsMM'],6),round(c['models'][n]['heldMeanVisibleSemanticMaskIoU'],6)) for n in ('A','B')])
print('Actual original-angle/color and clay/wire boards at full resolution:')
display(Image(filename='results/actual-identity-comparison.jpg',width=1120))
display(Image(filename='results/actual-identity-clay-wire.jpg',width=1120))"""),
M("""## Physical source-relative native expression stress
Same actual original native vrc_blink and jawOpen +1 deltas, unmodified, superposed separately on original true identity and inferred native identity. No new author combination source, no full continuous animation or rig verification. Native actual source already has strict intersections in anatomical layers and some main skin. Require *no novel identities* vs exact source-state crossing pairs, not a falsely stated absolute zero collision. All original source geometry indexing, optical/carrier basis, original UV and expression dP unchanged."""),
C("""tot={k:{c:0 for c in ('skin','selected')} for k in ('A','B')}
for case in ev['actualCases']:
    for state,v in case['actualNativeIdentityAndExpressionPhysical'].items():
        s=v['actualAuthor'];a=v['A'];b=v['B']
        d=[(q['skin']['novelVsExactAuthor'],q['selected']['novelVsExactAuthor']) for q in (a,b)]
        print(case['case'],state,'actual author skin/selected',s['skin']['pairs'],s['selected']['pairs'],'novel A/B',d)
        for arm in ('A','B'):
            for channel in ('skin','selected'):tot[arm][channel]+=v[arm][channel]['novelVsExactAuthor']
for n in ('A','B'):
    assert tot[n]['skin']==ev['aggregate'][n]['actualTotalNewSkinStrictPairs']
    assert tot[n]['selected']==ev['aggregate'][n]['actualTotalNewSelectedStrictPairs']
print('Total novel occurrences, not distinct temporal crossing events:',tot)
print('Unique exact native coordinate states physically computed:',ev['actualPhysicalCacheAccounting']['computed'])
display(Image(filename='results/actual-native-expression-check.jpg',width=970))"""),
M("""## Reuse and limitations
The actual source bank suggests measuring frontal lower widths/height for contour and jaw, nasal pigment height for nose, iris width for size, and front/near-profile iris Y or lid/brow Y for vertical eye placement. These are gauge-dependent projected measurements. Actual source sensitivity data in `actual-function-observation-sensitivity.json`, not generic anatomy/true 3D landmarks. Use independently measured semantic visibility and calibrated camera, source-compatible native deltas, and actual candidate contact/pose checks. Independent noisy observation/unknown-source/full-head extrapolation remains untested. The source posterior lacks anatomy; existing author contacts are preserved, not certified safe. The extracted helper does not perform fitting or cure incompatible morph mixtures."""),
C("""mod=load('results/signed-family-replay.json')
assert mod['moduleSHA']==sha('signed_family.py')
assert mod['actualFrozenCandidateSHA']==sha('results/candidate-freeze.json')
assert all(x['PExact'] and x['bank21AndFinalScoreExact'] for x in mod['actualExactEightNativeP'])
print('Actual post-freeze raw native coordinate equality:',len(mod['actualExactEightNativeP']))
print('Actual bank scores independently reproduced:',mod['actualAllBankScoresExact'],'final scores',mod['actualFinalScoresExact'])
print('Invalid contract guards:',mod['invalidContractGuards'])
print('No new fit/render for reusable extraction.')
print('Actual source prior and held scope:',ev['scope'])"""),
]
shell=InteractiveShell.instance()
n=0
for c in cells:
 if c.cell_type!='code':continue
 n+=1
 with capture_output(stdout=True,stderr=True,display=True) as cap:
  r=shell.run_cell(c.source,store_history=False)
 if not r.success:
  raise RuntimeError(f'cell {n} failure: {r.error_before_exec or r.error_in_exec}')
 c.execution_count=n;c.outputs=[]
 if cap.stdout:c.outputs.append(nbf.v4.new_output('stream',name='stdout',text=cap.stdout))
 if cap.stderr:c.outputs.append(nbf.v4.new_output('stream',name='stderr',text=cap.stderr))
 for o in cap.outputs:
  c.outputs.append(nbf.v4.new_output('display_data',data=o.data,metadata=o.metadata))
nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.14.4'},'animake_execution_scope':'Executed local IPython in-process readback; no fit or rendering. Source input truth disclosed only in reader after actual candidate freeze.'})
nbf.validate(nb);nbf.write(nb,H/'experiment.ipynb')
print('Executed reader',n,'code cells',sum(len(x.get('outputs',[])) for x in cells),'outputs')
