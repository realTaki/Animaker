"""One current actual executed Q9/e30 reader, no new render/fit."""
from pathlib import Path
import os,nbformat as nbf
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
D=Path(__file__).resolve().parent;H=D/'handoff';os.chdir(H)
M=nbf.v4.new_markdown_cell;C=nbf.v4.new_code_cell
cells=[
M("""# Q9/e30 — Actual native local hand shape observed at two calibrated image resolutions
**Both recover the original shape exactly; high resolution reduces sampled strength ambiguity.** Original actual licensed CC0 Siroino Works [SiroinoSotai PC](https://booth.pm/ja/items/8268676) headless native body from known original source. Three genuine original author local Hand_M / LowerArm_M / LowerArm_Slim key endpoints, not an injected deformation or e26 global All_* refit. Same known source local key basis, measured world sections, actual camera ray directions and pose, same scalar solver. A ordinary whole-body 512² source, B independently captured actual zoomed512² source (4.33× metric pixel resolution). Same-source known function prior, not a new identity validation or unknown-camera estimate."""),
C("""import json,hashlib,numpy as np
from pathlib import Path
from PIL import Image as PILImage
from IPython.display import Image,display
from projected_sections import slab_sections,section_delta_residual
P=Path('.');load=lambda p:json.loads((P/p).read_text());sha=lambda p:hashlib.sha256((P/p).read_bytes()).hexdigest()
N=load('results/neutral-prior-lock.json');O=load('observations/observation-lock.json');F=load('results/candidate-freeze.json');E=load('results/evaluation.json');T=load('results/author-target-receipt.json')
assert sha('protocol.md')==O['protocolSHA']==F['protocolSHA']==E['protocolSHA']
assert sha('results/neutral-prior-lock.json')==O['neutralPriorLockSHA']==F['neutralPriorLockSHA']
assert sha('observations/observation-lock.json')==F['observationLockSHA']
assert sha('results/candidate-freeze.json')==E['candidateFreezeSHA']
assert sha('results/author-target-receipt.json')==O['privateAuthorTargetLockSHA']==E['actualAuthorTargetLockSHA']
for row in (P/'source/prelock.sha256').read_text().splitlines():
    h,p=row.split(maxsplit=1);assert sha(p)==h
for n,h in E['boards'].items():assert sha('results/'+n)==h
print('Original actual native source-index array',N['nativeSourceOriginalArraySHA'],'source original GLB',E['actualOriginalNativeGLBSHA'])
print('Exact prefit, actual observations, candidate, private truth disclosed-after-fit and actual boards verified.')
print('Actual source scout native option physical:',load('scout/native-hand-resolution-qualification.json')['actualAuthorNativeLocalOptions'])"""),
M("""## Same world sections at distinct calibrated image resolutions
Two actual orthographic image directions front and top, fixed known source native T pose. Same 13 physical world x slabs (±1.5mm), same projection axes, actual low/high extent and total occupied thickness, two views =78 scalars each. Full body A 2.539 mm/pixel; actual close B .586 mm/pixel. Data are ordinary RGB masks, not body-part labels or target world coordinates. B continuing forearm deliberately outside low-X frame, but all measured stations fully visible. Low-resolution source cropped/upscaled for **display only**. Actual3/3 source cases pass all station eligibility."""),
C("""sc=load('scout/neutral-resolution-qualification.json');st=sc['worldXStationsM'];half=sc['worldXHalfSlabM'];nr=N['actualNeutral'];obs={}
def measured(fn,cam):
    q=np.asarray(PILImage.open(P/fn));M=np.any(q<240,axis=2);axes=np.asarray(cam['axes_right_up_back']);center=np.asarray(cam['target_m'])
    return slab_sections(M,pixels_per_metre=cam['pixels_per_metre_at_target'],horizontal_center_m=center@axes[0],up_center_m=center@axes[1],stations_m=st,half_slab_m=half)
count=0
for a,r in nr.items():
    for v,z in r.items():
        fn=f'results/neutral-{a}-{v}.png';assert sha(fn)==z['actualRGBSHA'];assert measured(fn,z['camera'])==z['measurements'];count+=1
        print(a,v,'actual mm/pixel',1000/z['camera']['pixels_per_metre_at_target'],'actual station column count range',min(x['physicalSlabColumns']for x in z['measurements'].values()),max(x['physicalSlabColumns']for x in z['measurements'].values()))
for c,r in O['actualCases'].items():
    obs[c]={}
    for a,v in r['observations'].items():
        obs[c][a]={}
        for k,z in v.items():
            fn=f'observations/{c}-{a}-{k}.png';assert sha(fn)==z['actualRGBSHA'];x=measured(fn,nr[a][k]['camera']);assert x==z['measurements'];obs[c][a][k]=x;count+=1
            assert z['qualified'] and all(a['qualified']for a in x.values())
    print(c,'all actual measurement conditions qualified',r['actualCaseQualified'])
assert count==16
display(Image(filename='results/actual-source-resolution-board.jpg',width=780))"""),
M("""## Actual matched native function fit; tie ambiguity
Same native original four local source keys, one exclusive shape type and amplitude, 17 coarse and 21 local strength proposals, 76 actual render calls each eligible arm. Measured delta from actual neutral at same resolution. Both native key and actual source weight recover exact, zero discrete section objective. Higher resolution captures more nonzero scalar changes in real source, narrows tested strength aliases. Original source truth disclosed only after candidate freeze; deterministic coarse winner retained in ties with later exact fine candidates. The finer sampled set is not a continuous confidence interval, global uniqueness or noise-resistance result."""),
C("""d=load('results/projected-section-readback.json');amb=d['actualStrengthSampleAmbiguity']
for c,q in zip(F['actualCases'],amb):
    print(c['case'],T[c['case']]['nativeAuthorLocalKey'])
    for a,x in zip(c['arms'],q['arms']):
        arm=a['arm'];z=T[c['case']]
        assert a['candidateSHA']==z['actualTrueTargetSHA']
        print(arm,'key/w',a['nativeKey'],a['strength'],'zero actual objective',a['actualFinalDataScore'],'render calls',a['actualRenderCount'],'sec',round(a['actualElapsedSec'],3))
        for b in a['actualShapeBankProposals']+a['actualFineProposals']:
            r=[]
            for v,rr in b['actualPerStation'].items():
                for sta,t in rr.items():
                    n=nr[arm][v]['measurements'][sta]['observedOuterLowHighTotalThicknessMM']
                    target=obs[c['case']][arm][v][sta]['observedOuterLowHighTotalThicknessMM']
                    pred=t['actualPredictedMeasurement']['observedOuterLowHighTotalThicknessMM']
                    p=section_delta_residual(target,n,pred,n)
                    assert p.tolist()==t['actualResidualMM'];r.extend(p.tolist())
            assert float(np.mean(np.square(r)))==b['meanSquaredMeasuredDeltaMM']
        zeros=sorted(set(r['strength']for r in a['actualFineProposals']if r['meanSquaredMeasuredDeltaMM']==0))
        assert zeros==x['actualExactZeroMeasuredDeltaStrengthSamples']
        print(' actual changed scalars',x['actualNonzeroMeasuredDeltaCount'],'/78; minimum actual nonzero mm',x['actualMinNonzeroDeltaMM'],'sampled exact-data-zero strengths',zeros)
print('Actual A/B both exact three native author endpoint P arrays; no accuracy superiority.')"""),
M("""## Actual new held true local anatomy
True authored source target geometry is evaluator-only, compare same-index selected positive hand/forearm source region, new held true local camera yaw/pitch. Both A/B exact original source native local/moved geometry and held visibility/depth. Original source actor's complete geometry is rendered, evaluator identifies source local visible face region only after candidate freeze, no target part-owned observation input. Same actual candidate P byte SHA verifies exact-coordinate cache; identical output PNG reused without redundant rerender. All 15 actual held source views real, not duplicated blind outputs."""),
C("""for c in E['actualCases']:
    print(c['case'],{a:(z['trueLocalGeometry']['RMSMM'],z['trueMovedLocalGeometry']['RMSMM'],z['heldMeanLocalMaskIoU'],z['heldMeanCommonLocalDepthMM'])for a,z in c['arms'].items()})
    for j,z in c['heldViews'].items():
        h=z['actualRenderedRGBReceipt']
        assert len({r['exactPBytesSHA']for r in h.values()})==1
        assert len({r['actualRGBSHA']for r in h.values()})==1
        for n,v in h.items():assert sha(v['path'])==v['actualRGBSHA']
print('Both absolute gates:',{a:v['gates']for a,v in E['aggregate'].items()})
print('B relative noninferiority conditions:',E['relativeGates'])
print('Actual held renderer unique coordinate+view observations',E['actualHeldRenderCache']['computedUnique'],'actual references',len(E['actualHeldRenderCache']['reads']))
display(Image(filename='results/actual-held-hand-board.jpg',width=1020))"""),
M("""## Original native physical stress retained
Actual original standard GLB source with native original key weights, 60 joints, all original P/N shape slots, original indices/corner UV, bind and the previous native source 3-NaN weight repair as known exact Float32 source slots. Existing actual source diagnostic Finger_L_curl (not captured motion), half/full and rest. Source already contains local finger/hand strict pairs, do not claim absolute clear; no new local/internal or cross-context pair identities. Exact source/candidate P and native posed coordinates permit safe exact-byte physical cache reuse. Actual zero native differences, no general dynamic hand reconstruction or new role art claim."""),
C("""print('Actual true native readback:',E['actualNativeReadback'])
for c in E['actualCases']:
    for s,z in c['actualNativeStress'].items():
        print(c['case'],s,'author native',z['actualAuthorSourcePairs'],'new A/B',[len(z['arms'][k]['newVsAuthorPairIDs'])for k in 'AB'])
        assert all(z['arms'][k]['actualNativePByteEqualToAuthor']for k in 'AB')
print('Actual physical uniquely computed states',E['actualPhysicalCache']['computedUnique'],'actual pose coordinate reads',len(E['actualPhysicalCache']['reads']))
display(Image(filename='results/actual-native-finger-board.jpg',width=960))"""),
M("""## Practical interpretation and replay
Both low and high resolution source views recover these actual original native author endpoints exactly. Closeups nevertheless resolve more of the sampled local strength ambiguity; consider as useful independent observations when small controls are indistinguishable. Current chosen +1 bank-first result already sufficient, so no superiority claim. Fixed camera, same actual native source actor, ordinary controlled RGB masks and true known source key dictionary. No test of new identity, unknown scale/pose/AI noise or general hand segmentation. Post-freeze primitive measures projected physical slab extents and summed occupied thickness on observed mask; coordinates are not hidden 3D geometry. Original first evaluator JSON failed conversion of np.int64 after true numeric computation; exact recovery converts integer counts only and preserves all original actual held RGB bytes. Actual final source and candidate unchanged."""),
C("""r=load('results/projected-section-readback.json')
assert r['actualModuleSHA']==sha('projected_sections.py') and r['actualCandidateFreezeSHA']==sha('results/candidate-freeze.json') and r['actualEvaluationSHA']==sha('results/evaluation.json')
print('Actual RGB readback images',r['actualRGBReadbackImages'],'physical station parity',r['actualPhysicalSlabRecordParity'],'actual recorded proposal scores',r['actualRecordedProposalScoreParity'],'actual per-station residual checks incl final',r['actualPerStationResidualParityIncludingFinal'],'guard tests',r['invalidContractGuards'])
print('Source original exact evaluator recovery:',load('source/evaluator-serialization-amendment.json')['scope'])
print(r['scope'])"""),
]
shell=InteractiveShell.instance();k=0
for c in cells:
    if c.cell_type!='code':continue
    k+=1
    with capture_output(stdout=True,stderr=True,display=True)as cap:r=shell.run_cell(c.source,store_history=False)
    if not r.success:raise RuntimeError(f'cell {k}: {r.error_before_exec or r.error_in_exec}')
    c.execution_count=k;c.outputs=[]
    if cap.stdout:c.outputs.append(nbf.v4.new_output('stream',name='stdout',text=cap.stdout))
    if cap.stderr:c.outputs.append(nbf.v4.new_output('stream',name='stderr',text=cap.stderr))
    for o in cap.outputs:c.outputs.append(nbf.v4.new_output('display_data',data=o.data,metadata=o.metadata))
nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'},'language_info':{'name':'python','version':'3.14.4'},'animake_execution_scope':'Actual local IPython readback; no new fitting/render.'})
nbf.validate(nb);nbf.write(nb,H/'experiment.ipynb');print('Actual executed',k,'code cells',sum(len(c.get('outputs',[]))for c in cells),'outputs')
