"""Single actual executed Q2/e22 reader, source-safe PNG+numeric evidence readback only."""
from pathlib import Path
import os,nbformat as nbf
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
D=Path(__file__).resolve().parent;H=D/'handoff';os.chdir(H)
M=nbf.v4.new_markdown_cell;C=nbf.v4.new_code_cell
cells=[
M("""# Q2/e22 — Does actual visibility improve inference of native gaze shape from a near-eye observation?
**Two real eligible source states: positive B. One original source state: observation abstention.** Original actual CC0 Akane PC1.1 creator minto_akayama, [source](https://booth.pm/ja/items/8861598), known actual native original optical functions. Use genuine original author native PUPIL_right/top/under keys (+1 stored endpoint); third lower gaze has no qualified bright red cue in the measured ROI. Same target observations, same native source geometry and four native directional key dictionary, known exact camera, same deterministic scalar search. A competent isolated near-eye material projection calibrated against its own neutral; B actual full original head-rendered visibility-censored prediction. No source target 3D/part masks in fitting. Actual complete posterior native head shell and open neck; original selected visible anatomy3884T, actual visible optical group244V/416T, additional original hidden alternative optical layers not physically certified. No new arbitrary role or general camera inference."""),
C("""import numpy as np,json,hashlib
from pathlib import Path
from PIL import Image as PILImage
from IPython.display import Image,display
from visible_landmark_shift import cue_centroid,shift_residual
P=Path('.');load=lambda p:json.loads((P/p).read_text());sha=lambda p:hashlib.sha256((P/p).read_bytes()).hexdigest()
n=load('results/neutral-observation-lock.json');ob=load('observations/observation-lock.json');f=load('results/candidate-freeze.json');ev=load('results/evaluation.json');truth=load('results/author-target-receipt.json')
assert sha('protocol.md')==ob['protocolSHA']==f['protocolSHA']==ev['protocolSHA']
assert sha('results/neutral-observation-lock.json')==ob['actualNeutralObservationLockSHA']==f['sourceNeutralObservationLockSHA']
assert sha('observations/observation-lock.json')==f['observationLockSHA']
assert sha('results/candidate-freeze.json')==ev['candidateFreezeSHA']
assert sha('results/author-target-receipt.json')==ob['privateAuthorTargetLockSHA']==ev['actualAuthorTargetLockSHA']
for name in ['source/prelock.sha256','source/evaluator-preheld.sha256']:
    for line in (P/name).read_text().splitlines():
        h,k=line.split(maxsplit=1);assert sha(k)==h
for k,h in ev['boards'].items():assert sha('results/'+k)==h
print('Actual native source FBX/atlas',n['sourceFBXSHA'],n['sourceAtlasSHA'])
print('Actual native original selected physical optic V:',n['actualSelectedOpticsV'],'native directional support',n['actualSourceOnlyGazeControlSupport'])
print('Known actual training cameras:',n['actualKnownCamera'])
print('Original native source physical qualification:',load('scout/source-native-gaze-physical-qualification.json')['nativeAuthorSourceStates'])
print('Exact prereg, actual source, frozen candidates, hidden author and actual evaluator boards matched.')"""),
M("""## Ordinary RGB cue and source observation qualification
Actual calibrated original source unlit RGB material; bright red near-eye color threshold calibrated on original neutral source only, fixed source-known near ROI. Neutral isolated vs visible centroid bias per actual near-eye view only .096/.096/.528px (do not exploit much larger whole-eye aggregate bias). A and B both receive the same actual visible near-eye measured shift relative to observed full neutral. No source part segmentation in target input. Require actual at least20 observed cue pixels each view, two qualifying views with opposite signs per case. Third actual author target lower gaze dark pupil remains but red cue disappears; no fake center, no fit/no new held evaluation."""),
C("""def cue(rgb):
    a=np.asarray(rgb).astype(np.int16);yy=np.arange(len(a))[:,None]
    return (a[:,:,0]>=150)&(a[:,:,0]-a[:,:,1]>=70)&(a[:,:,0]-a[:,:,2]>=90)&(yy>=197)&(yy<265)
def roi(r):
    x=np.arange(384)[None,:];return x>=r['sourceNeutralProjectedMidX'] if r['fixedRoiPositiveX'] else x<r['sourceNeutralProjectedMidX']
N=n['actualNeutralRows'];seen={};cnt=0
for y,r in N.items():
    for k in ['visible','isolated']:
        p=f'results/neutral-{int(y):+d}-{k}.png';assert sha(p)==r[k+'RGBSHA'];a=np.asarray(PILImage.open(P/p))
        assert cue_centroid(cue(a)&roi(r['roi']))==r[k+'Neutral'];cnt+=1
    print('neutral',y,'visible/isolated',r['visibleNeutral'],r['isolatedNeutral'])
for c,r in ob['actualCases'].items():
    seen[c]={}
    for y,v in r['views'].items():
        p=f'observations/{c}-{int(y):+d}.png';assert sha(p)==v['rgbSHA'];a=np.asarray(PILImage.open(P/p));q=cue_centroid(cue(a)&roi(N[y]['roi']))
        assert q==v['actualObservedCue'];seen[c][y]=q;cnt+=1
    print(c,'actual source observed red pixels',[x['actualPixels']for x in seen[c].values()],'active',r['qualifiedActiveYaw'],'eligible',r['caseQualified'])
assert cnt==15
print('Actual 15 neutral and target RGB hashes and centroids exact. Cohort:',ev['cohortActualSourceQualification'])
display(Image(filename='results/actual-observation-and-abstention.jpg',width=680))"""),
M("""## Same native direction/strength and same centroid shift objective, different forward expectation
Original actual four native direction functions. Both use same 17 source bank proposals plus21 local amplitudes. A isolated physical near optical RGB cue displacement relative to its isolated neutral; B from actual full source geometry visible cue relative to its visible neutral. Static calibration offset removed, identical target shift. If candidate cue absent, apply fixed 20px penalty per previously qualified observed coordinate; never drop a row. Direction and native amplitude are not spherical gaze degrees. Inference never reads target key/XYZ or target part masks. Same proposed render counts but full visibility is more expensive than isolated optical projection."""),
C("""checks=0
for c in f['actualCases']:
    case=c['case']
    if not c['caseQualified']:
        print(case,'predeclared source visibility abstention; no fit');assert not c['arms'];continue
    t=truth[case]
    print(case,'actual author',t['actualAuthorKey'])
    for a in c['arms']:
        nb='isolatedNeutral'if a['arm']=='A'else'visibleNeutral'
        for z in a['actualBankProposals']+a['actualFineProposals']:
            rr=[]
            for y,v in z['perView'].items():
                d=shift_residual(seen[case][y]['centroidXY'],N[y]['visibleNeutral']['centroidXY'],v['actualForwardCue']['centroidXY'],N[y][nb]['centroidXY'])
                assert d.tolist()==v['fixedResidualPx'];rr.extend(d.tolist());checks+=1
            assert float(np.mean(np.square(rr)))==z['meanSquaredPixelResidual']
        print(a['arm'],a['nativeKey'],a['strength'],'actual observed shift RMSEpx',np.sqrt(a['actualFinalObservedShiftScore']),'render calls',a['actualRenderCount'],'sec',round(a['actualElapsedSec'],3),'native author P byte exact',a['actualFrozenCandidateSHA']==t['actualTrueTargetSHA'])
print('Actual 456 recorded per-view proposal residuals exact:',checks)
display(Image(filename='results/actual-fit-visibility-board.jpg',width=1120))"""),
M("""## True geometry and five new held cameras per eligible author case
Actual original native gaze source vertices in evaluator only, new held -75,-35,0,+35,+85 true calibrated views after fit. Source-specific visible geometry owner masks only used in evaluator (not fit). For top native key A estimates .95 instead of 1; B exact. These are small source-specific changes but actual near optical contour/contact matters. Baseline right both exact. B/source all ten held PNG bytes identical. Only 2/3 source candidates fit, disclose full cohort not accepted as a universal gaze system."""),
C("""for c in ev['actualCases']:
    if not c['sourceCaseQualified']:
        print(c['case'],c['actualAuthorKeyForAcquisitionOnly'],c['scope']);continue
    print(c['case'],'actual source label purity evaluator only',[(y,round(v['actualTargetCueNearEyeOwnerPrecisionEvaluatorOnly'],3),round(v['actualVisibleToIsolatedNearCuePixelRatio'],3))for y,v in c['trainingActualVisibilityDiagnosis'].items()])
    for a,z in c['arms'].items():
        print(a,'native actual iris RMS/p95',z['actualSelectedOpticalP']['RMSMM'],z['actualSelectedOpticalP']['p95MM'],'held cue/true optic IoU',z['heldMean_actualVisibleRedCueIoU'],z['heldMean_actualVisibleOpticalIoU'],'depth',z['heldMean_actualCommonVisibleOpticalDepthMAEMM'],'new strict occasions',z['actualNovelOpticalStrictPairOccurrences'])
    for y,x in c['heldViews'].items():
        h=x['actualRGBSHA'];assert h['source']==h['B']
        for j,k in h.items():assert sha(f'results/held/{c["case"]}-{j}-{int(y):+d}.png')==k
print('Actual absolute model gates (eligible only):', {k:v['gates']for k,v in ev['aggregate'].items()})
print('Actual relative gates:',ev['relativeGates'])
display(Image(filename='results/actual-held-gaze-board.jpg',width=1120))"""),
M("""## Actual native stress / physical preservation
Selected original iris optical groups vs actual original source skin/lid host. Original source host crossings exist in each original author identity. Compare true source and inferred gaze after unchanged native blink and mouth A stored +1 individually superposed. Not actual artist captured combination, full rig motion/export or hidden layer certificate; strict indices not tangency or clearance. A top adds actual source-relative host pairs (4/6/4); B exact original source, none novel. Outside native gaze support positions exact."""),
C("""for c in ev['actualCases']:
    if not c['sourceCaseQualified']:continue
    for name,z in c['actualNativeStress'].items():
        v={k:sum(len(a['newVsTrueSourcePairIDs'])for a in x['categories'].values())for k,x in z['arms'].items()}
        print(c['case'],name,'original author pair counts',z['actualTrueSourcePairs'],'new A/B',v)
        assert all(x['allUnchangedNonGazeNativeP']for x in z['arms'].values())
print('Actual native A costs',[(c['case'],round(c['arms'][0]['actualElapsedSec'],2),round(c['arms'][1]['actualElapsedSec'],2))for c in f['actualCases']if c['caseQualified']])
print('Physical source layers and true overlap remain; B no novel pair, not an absolute clear claim.')"""),
M("""## Practical source-supported method
An unoccluded material landmark is not always the same as what is visible through actual eyelids. Fit displacement through a renderer that predicts the visible observation, with a genuine source-qualified feature and explicit missing row/case gate. B improves this actual upper native gaze endpoint, but for right both exact, lower source bright-red cue unavailable. Both same known-source functions and true camera, known source material; actual near-eye color thresholds, nonchanging face, no new artist identity, arbitrary texture/illumination, AI/reference noise or complete gaze system validated. B substantially more CPU because it renders whole original face occlusion; isolated source projection cheaper. No posthoc red cue threshold changes for lower state. Alternative dark pupil feature not tested."""),
C("""h=load('results/visible-landmark-shift-replay.json')
assert h['actualModuleSHA']==sha('visible_landmark_shift.py') and h['actualCandidateFreezeSHA']==sha('results/candidate-freeze.json')
assert h['actualEvaluationSHA']==sha('results/evaluation.json')
print('Actual post-freeze helper RGB parity',h['actualNeutralAndTargetRGBParity'],'actual proposal scores',h['actualCandidateProposalRecordedScoreParity'],'actual per-view residuals',h['actualRecordedPerViewResidualParity'])
print('Actual missing prior-candidate predictions charged fixed residual:',h['actualRecordedMissingPredictions'])
print('Actual final objective parity',h['actualFinalScoreParity'],'invalid API guards',h['invalidArgumentGuards'],'actual B/source held pair exact',len(h['actualBSourceHeld10PNGByteExact']))
print(h['scope'])"""),
]
shell=InteractiveShell.instance();k=0
for c in cells:
    if c.cell_type!='code':continue
    k+=1
    with capture_output(stdout=True,stderr=True,display=True) as cap:r=shell.run_cell(c.source,store_history=False)
    if not r.success:raise RuntimeError(f'cell{k}: {r.error_before_exec or r.error_in_exec}')
    c.execution_count=k;c.outputs=[]
    if cap.stdout:c.outputs.append(nbf.v4.new_output('stream',name='stdout',text=cap.stdout))
    if cap.stderr:c.outputs.append(nbf.v4.new_output('stream',name='stderr',text=cap.stderr))
    for x in cap.outputs:c.outputs.append(nbf.v4.new_output('display_data',data=x.data,metadata=x.metadata))
nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'},'language_info':{'name':'python','version':'3.14.4'},'animake_execution_scope':'Executed local actual evidence readback; no new fit/render.'})
nbf.validate(nb);nbf.write(nb,H/'experiment.ipynb');print('Executed',k,'code cells',sum(len(c.get('outputs',[]))for c in cells),'outputs')
