"""One actual executed reader, no new fit, camera render or evaluation."""
from pathlib import Path
import os,nbformat as nbf
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
D=Path(__file__).resolve().parent;H=D/'handoff';os.chdir(H)
M=nbf.v4.new_markdown_cell;C=nbf.v4.new_code_cell
cells=[
M("""# Q1/e7 — Can unchanged visible facial pigment decouple unknown yaw from native ear identity?
**Both methods pass, scoped equivalence.** Original actual CC0 Akane PC1.1 creator minto_akayama, [source](https://booth.pm/ja/items/8861598). Two genuine stored author local ear options, native complete anterior/rear skin with actual independent closed ears, same original known compatible shape dictionary. Three genuine actual observation cameras unknown to fitted solver, fixed known remaining camera gauge. Whole contour A versus stable observed RGB optical pigment B, then identical local ear type/strength fit. True target yaw/identity positions/held images unavailable to fitter. Both recover exactly; no fabricated contour failure. Same-source known identity functions, not learned general anime camera or source-independent reconstruction."""),
C("""import json,hashlib,numpy as np
from pathlib import Path
from PIL import Image as PILImage
from IPython.display import Image,display
from rgb_camera_cues import flat_background_foreground,chromatic_region,rank_yaw_scores
P=Path('.');load=lambda p:json.loads((P/p).read_text());sha=lambda p:hashlib.sha256((P/p).read_bytes()).hexdigest()
ob=load('observations/observation-lock.json');f=load('results/candidate-freeze.json');e=load('results/evaluation.json');q=load('results/neutral-gauge-qualification.json')
truth=load('results/author-camera-target-receipt.json')
assert sha('protocol.md')==ob['protocolSHA']==f['protocolSHA']==e['protocolSHA']
assert sha('observations/observation-lock.json')==f['sourceObservationLockSHA']
assert sha('results/candidate-freeze.json')==e['candidateFreezeSHA']
assert sha('results/author-camera-target-receipt.json')==e['privateEvaluatorTargetLockSHA']==ob['privateEvaluatorTargetLockSHA']
for line in (P/'source/prelock.sha256').read_text().splitlines():
    h,n=line.split(maxsplit=1);assert sha(n)==h
for n,h in e['boards'].items():assert sha('results/'+n)==h
print('Original source exact FBX and texture:',q['actualSourceFBXSHA'],q['actualSourceAtlasSHA'])
print('Actual selected anatomy T:',q['selectedNativeTriangles'],'actual ear V',q['nativeEarV'])
print('Actual known camera gauge:',q['knownGauge'])
print('Exact protocol, source observation, candidate, hidden author/camera and actual board hashes verified.')
print('Source original ear qualification:',load('scout/source-ear-physical-qualification.json')['sourceNativeOriginalEndpoints'])"""),
M("""## Actual ordinary RGB source observations (not oracle part masks)
Both source endpoints only move two independent native ear shells, all main face/optical geometry unchanged. Two actual source images at each of three unknown yaw views, direct original unlit texture under known neutral center/scale/pitch. Optical pigment extracted by calibrated ordinary RGB color-excess in fixed image row band; includes visible red lash and iris part, not an anatomical iris label. Source winner alpha anomalies checked actual zero, no source view clipping; no target world-point correspondences. Reproduce masks from actual source RGB only. Neutral source condition already qualified ±80°."""),
C("""seen={}
for c,r in ob['actualCases'].items():
    seen[c]={}
    for v,z in r['views'].items():
        fn=f'observations/{c}-{v}.png';assert sha(fn)==z['rgbSHA'];rgb=np.asarray(PILImage.open(P/fn))
        outer=flat_background_foreground(rgb);optical=chromatic_region(rgb,row_bounds=(242,313))
        assert int(outer.sum())==z['ordinaryForegroundPixels'] and int(optical.sum())==z['ordinaryOpticalPigmentPixels']
        assert z['qualified'] and not z['clipped'] and z['actualWinningAtlasAlphaUnder128']==0
        seen[c][v]=(outer,optical)
        print(c,v,'actual foreground',outer.sum(),'actual optical',optical.sum())
for v,a in seen['case01'].items():
    b=seen['case02'][v]
    assert np.array_equal(a[1],b[1])
    print(v,'actual between-ear-variant foreground difference',int((a[0]^b[0]).sum()),'optical cue bit exact')
display(Image(filename='results/actual-observation-board.jpg',width=680))"""),
M("""## Actual camera inference matches both cues, exact ear estimation thereafter
Same actual 81 neutral source yaw bank (2° global), 17 local .25° per view, same cue IoU threshold0.75. Only observation difference: neutral whole outline A versus source-neutral optical pigment B. Camera truth disclosed here *after freeze*. Then identical 30 native-function proposals ×3 views each from actual two original artist ear types + amplitude. A contour scores lower because true ear pose differs from neutral, yet the true angle is selected. B's independent cue is invariant, but no accuracy win: actual true settings happen to lie on the finite yaw sample lattice. Neither frame drift nor other camera gauges were inferred."""),
C("""for c in f['actualCases']:
    case=c['case'];t=truth[case]
    print(case,t['nativeArtistKey'],t['trueYawByView'])
    for a in c['arms']:
        errors=[]
        for v,z in a['cameras'].items():
            x=rank_yaw_scores(z['coarseBankIoUByYaw']);y=rank_yaw_scores(z['fineIoUByYaw'])
            assert x['yaw']==z['bestCoarseYaw']and x['margin']==z['coarseBestMargin']
            assert y['yaw']==z['estimatedYaw'] and y['IoU']==z['bestCueIoU']and y['margin']==z['fineBestMargin']
            errors.append(y['yaw']-t['trueYawByView'][v])
            print(a['arm'],v,'yaw',y['yaw'],'cue IoU',round(y['IoU'],7),'actual local score gap',round(y['margin'],7),'charged',z['sharedBankCharged']+z['actualFineRenders'])
        assert all(x==0 for x in errors)
        assert a['actualCandidateSHA']==t['trueTargetSHA']
        print(a['arm'],'native shape',a['nativeKey'],a['strength'],'true actual candidate P byte exact','shape IoU',a['bestShapeTrainMeanContourIoU'],'proposals',a['shapeChargedProposals'],'sec',round(a['elapsedSec'],3))
print('Actual physically rendered shared neutral bank:',f['commonNeutralBankActualRenders'],'sec',round(f['commonNeutralBankRuntimeSec'],3))
display(Image(filename='results/actual-camera-shape-board.jpg',width=1150))"""),
M("""## Actual new known-view held geometry
Five fresh actual held camera views per target, never rendered until after both candidate locks. Exact actual source native full and ear P, actual common visible depth, and actual projected visible ear owner masks used only by evaluator. Both return identical source PNG pixels. A/B satisfy every predeclared absolute numerical/physical criterion plus eligibility. B meets conditional relative noninferiority because A originally exact, no comparative superiority. Held angle is fixed known for evaluating shape; not another yaw estimate."""),
C("""for c in e['actualCases']:
    print(c['case'])
    for n,z in c['arms'].items():
        print(n,'camera MAE/max',z['actualCameraMAEDeg'],z['actualCameraMaxErrorDeg'],'ear native RMS/p95',z['actualEarP']['RMSMM'],z['actualEarP']['p95MM'],'held whole/ear IoU',z['heldMeanWholeRGBForegroundIoU'],z['heldMeanActualVisibleEarIoU'],'depth',z['heldMeanActualCommonVisibleDepthMAEMM'])
    for y,z in c['heldViews'].items():
        assert len(set(z['actualSourceAndCandidateRGBSHA'].values()))==1
        for n,h in z['actualSourceAndCandidateRGBSHA'].items():assert sha(f'results/held/{c["case"]}-{n}-{int(y):+d}.png')==h
print('Actual gates A/B plus qualifier:',{k:v['gates']for k,v in e['aggregate'].items()})
print('Actual B relative condition gates:',e['relativeGates'])
display(Image(filename='results/actual-held-ear-board.jpg',width=1120))"""),
M("""## Physical source-relative preservation
Original native separate ears intersect the host at their attachment (44/46 strict pairs per ear in the two true native source options). True source original ear self and ear-ear strict0, zero degenerate. Actual native identity and source original blink / A mouth stress deltas separately superposed on each inferred identity, not new authored expression recordings or full animation. Same exact source P/index and no novel source-relative ear physical pair IDs. Scope excludes original alternative hidden native layers and general clearance."""),
C("""for c in e['actualCases']:
    for s,z in c['nativePhysicalStates'].items():
        nov={n:sum(len(k['newVsTruePairIDs'])for k in v['categories'].values())for n,v in z['arms'].items()}
        print(c['case'],s,'source actual pair counts',z['actualAuthorSourcePairCounts'],'new A/B',nov)
        assert all(v['allNonEarNativeStressPExact']for v in z['arms'].values())
        assert all(n==0 for n in nov.values())
print('All original source host overlaps preserved, not an absolute zero-intersection claim.')"""),
M("""## Practical reuse and evidence limit
B's cue-specific local IoU score gap is larger than A's in this controlled observation system, but mask sizes/score scales differ; it is *not* a noise confidence interval or measured superiority. Exact current source camera-lattice result and two original same-source shape controls only. Third source profile silhouette identical for the two true ear states: use informative views and qualify actual support. Known prior source functions can be fit precisely; competent contour cue sufficient here. Independent optical observations helpful as optional redundant checks, with actual color/visibility/camera qualification. No external image or AI noise, source transfer, model art or broad robustness claim. Pure post-freeze helper handles explicit flat-background and calibrated chromatic region observations and deterministic yaw ranking; actual reused recorded score/PNG parity only, no new fit/render."""),
C("""r=load('results/rgb-camera-cue-replay.json')
assert r['actualModuleSHA']==sha('rgb_camera_cues.py') and r['candidateFreezeSHA']==sha('results/candidate-freeze.json')
assert r['actualEvaluationSHA']==sha('results/evaluation.json')
print('Actual RGB mask parity',len(r['actual13RGBParity']),'actual camera record rankings',len(r['actual12CameraScoreRankParity']),'held exact source/A/B PNGs',len(r['actualHeld10RGBSourceABByteExact']))
print('Actual cross-ear cues',r['actualCrossEarVariantCueInvariance'])
for n in 'AB':
    gaps=[x['actualFineBestGap']for x in r['actual12CameraScoreRankParity']if x['arm']==n]
    print(n,'observed cue-specific fine score gap range',min(gaps),max(gaps))
print('Invalid API guards',r['badArgumentGuards'],'. No new fit or render.')"""),
]
shell=InteractiveShell.instance();n=0
for c in cells:
    if c.cell_type!='code':continue
    n+=1
    with capture_output(stdout=True,stderr=True,display=True)as cap:r=shell.run_cell(c.source,store_history=False)
    if not r.success:raise RuntimeError(f'cell {n}: {r.error_before_exec or r.error_in_exec}')
    c.execution_count=n;c.outputs=[]
    if cap.stdout:c.outputs.append(nbf.v4.new_output('stream',name='stdout',text=cap.stdout))
    if cap.stderr:c.outputs.append(nbf.v4.new_output('stream',name='stderr',text=cap.stderr))
    for x in cap.outputs:c.outputs.append(nbf.v4.new_output('display_data',data=x.data,metadata=x.metadata))
nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'},'language_info':{'name':'python','version':'3.14.4'},'animake_execution_scope':'Executed in-process local evidence readback. No fitting/rendering.'})
nbf.validate(nb);nbf.write(nb,H/'experiment.ipynb');print('Actual notebook',n,'code cells',sum(len(c.get('outputs',[]))for c in cells),'outputs')
