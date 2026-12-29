from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,shutil,os
import nbformat as nbf
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
D=Path(__file__).parent;O=Path('${ANIMAKE_ANNULUS_STUDY_ROOT}');sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();J=lambda p:json.load(open(p));utc=lambda p:datetime.fromtimestamp(Path(p).stat().st_mtime,timezone.utc).isoformat()
locks=['section-qualification-prereg.sha256','atlas-chart-prelock.sha256','C-prereg.sha256','eval-prelock.sha256','C-freeze.sha256','stock-lock.sha256']
for n in locks:
 for line in (D/n).read_text().splitlines():
  h,f=line.split(maxsplit=1);assert sha(D/f.strip())==h,(n,f)
prior=O/'handoff/SHA256SUMS';assert sha(prior)=='4ee7265d4e335c07e41bcb6b93b9c5f0b6417900106b226cde3299415e4814dc'
for line in prior.read_text().splitlines():
 h,f=line.split(maxsplit=1);assert sha(prior.parent/f.strip())==h
a=J(D/'evaluation-new/result.json');b=J(D/'evaluation-historical-C/result.json');q=J(D/'atlas-diagnosis.json');s=J(D/'stock.json');f=J(D/'C-atlas-fit.json');p=J(D/'section-qualification.json');c=J(D/'atlas-chart-qualification.json');ex=J(D/'eval-native-export.json')
assert a['candidateFreezeSHA256']==b['candidateFreezeSHA256']==q['actualCandidateFreezeSHA256']==sha(D/'C-freeze.sha256')
assert q['actualNewHeldResultSHA256']==sha(D/'evaluation-new/result.json')
assert s['screenshotSHA256']==sha(D/'stock.png')
assets=['observed-sections-qualification.jpg','actual-compact-atlas-board.jpg','actual-native-stock-comparison.jpg','actual-atlas-fold-witness.jpg','actual-all-new-held.jpg','stock.png']
start=(D/'start.utc').read_text().strip();now=datetime.now(timezone.utc)
r={'id':'Q9/e19 continuation C','disposition':'REJECT 9/12 absolute and 3/6 primary vs A. Clear broad shape gain, proximal cuff and pose physical failures. Historical C-only 8/12 reject.','originalABSeal_sha256':sha(prior),'originalABSealExactFiles':len(prior.read_text().splitlines()),'actualSourceReceiptSHA256':sha(O/'native-akane-receipt.json'),'actualSourceObservationPacketSHA256':sha(O/'observation/packet.json'),'actualSourceLicenseScope':'Actual CC0 Akane native shoulder, related to Siroino, original exact source and rig/cuffs known; no independent anatomy or RGB-only claim. External immutable source readback in previous A/B study.','actualNewHeldResultSHA256':sha(D/'evaluation-new/result.json'),'actualHistoricalResultSHA256':sha(D/'evaluation-historical-C/result.json'),'actualCandidateSHA256':sha(D/'C-atlas.glb'),'actualLockSHA256':{n:sha(D/n)for n in locks},'actualQualification':{'section':p,'chart':c},'actualOneFit':f,'actualNativeExport':ex,'actualNewEvaluation':a,'actualHistoricalEvaluationCOnly':b,'actualPhysicalDiagnosis':q,'actualStockNativeReadback':s,'visualDisposition':'Personally viewed real source/actual A/B/C clay, wire, standard GLTFLoader, isolated red/blue/orange actual fold projection. C matches global rest underarm shape better; local sharp axillary scar/crease and true repeated raised contacts reject. No whole art pass.','actualAssetSHA256':{n:sha(D/n)for n in assets},'startUTC':start,'sourceObservedQualificationUTC':utc(D/'atlas-chart-qualification.json'),'candidateFrozenUTC':(D/'C-freeze.utc').read_text().strip(),'actualNewHeldCompleteUTC':utc(D/'evaluation-new/result.json'),'actualHistoricalCCompleteUTC':utc(D/'evaluation-historical-C/result.json'),'actualStockCompleteUTC':utc(D/'stock.png'),'evidenceCloseUTC':now.isoformat(),'wallElapsedSeconds':(now-datetime.fromisoformat(start.replace('Z','+00:00'))).total_seconds(),'measuredToolSeconds':{'sectionQualification':p['actualElapsedSeconds'],'atlasChartQualification':c['elapsedSeconds'],'singleBoundedSolve':f['solverWallSeconds'],'actualAllFitAndGuards':f['actualWallSeconds'],'newHeldAndNativePoseEvaluation':a['elapsedSeconds'],'historicalCOnlyEval':b['elapsedSeconds'],'stockNativeCapture':s['wallSeconds']},'timingScope':'Actual wall staging, source analysis, one fit, new independent held, C-only historical check, native render, review and packaging. Tool timers only when measured. PHX CPU, existing Python/Three r179. No rerun to time.'}
(D/'run-receipt.json').write_text(json.dumps(r,indent=2)+'\n')
nb=nbf.v4.new_notebook();nb.metadata['kernelspec']={'display_name':'Python 3','language':'python','name':'python3'};nb.cells=[nbf.v4.new_markdown_cell((D/'outcome.md').read_text())]
codes=["import json, hashlib\nfrom pathlib import Path\nfrom IPython.display import display, Image\nP=Path('.');r=json.loads((P/'run-receipt.json').read_text())\ndef asset(f):\n assert hashlib.sha256((P/f).read_bytes()).hexdigest()==r['actualAssetSHA256'][f]\n display(Image(filename=str(P/f)))\nprint(r['disposition'],r['actualSourceLicenseScope']);print('Original exact A/B files',r['originalABSealExactFiles']);s=r['actualQualification']['section'];print('Measured sections/bins',s['actualSectionXLocalMm'],s['actualSourceSupportProjectedSamples'],s['all5x24ObservedBinsPass'],s['actualPanelCounts']);print(r['actualQualification']['chart']);asset('observed-sections-qualification.jpg')",
"f=r['actualOneFit'];print('One fit factor/solver',f['actualChosenFixedFeasibleFactor'],f['solverStatus']);print('Geometry SHA',r['actualCandidateSHA256'],'max radial correction mm',f['actualMaxRadialChangeFromMeasuredPriorMm']);print('Actual new held and motion metrics',r['actualNewEvaluation']['aggregate']); print('Relative gates',[(k,v['gates'])for k,v in r['actualNewEvaluation']['comparison'].items()]);asset('actual-compact-atlas-board.jpg')",
"for state,v in r['actualNewEvaluation']['states'].items():print(state,[(k,d['actualStrictSelf'],d['actualStrictContext'],round(d['actualSeam']['p95'],2),d['newContextOriginalFaceIDsVsSource']) for k,d in v.items()]);print('Historical C-only, immutable previous A/B metric comparison',r['actualHistoricalEvaluationCOnly']['aggregate']);print('Standard native actual',r['actualStockNativeReadback']['roster']);asset('actual-native-stock-comparison.jpg')",
"q=r['actualPhysicalDiagnosis'];print(q['actualVisibleReverseNormalDiagnostic']);print('Actual worst C seams and adjacent folds',[(state,v['C']['worstSeams'][0],v['C']['worstInternalEdges'][0],v['C']['selfPairs'])for state,v in q['actualAllNativeStates'].items()]);asset('actual-atlas-fold-witness.jpg');asset('actual-all-new-held.jpg');print(r['visualDisposition']);print('Wall minutes',r['wallElapsedSeconds']/60,'Tool timing seconds',r['measuredToolSeconds'])"]
sh=InteractiveShell.instance();os.chdir(D)
for i,code in enumerate(codes,1):
 with capture_output(stdout=True,stderr=True,display=True)as cap:z=sh.run_cell(code,store_history=False)
 assert z.error_before_exec is None and z.error_in_exec is None,(i,z.error_before_exec,z.error_in_exec)
 out=[]
 if cap.stdout:out.append(nbf.v4.new_output('stream',name='stdout',text=cap.stdout))
 if cap.stderr:out.append(nbf.v4.new_output('stream',name='stderr',text=cap.stderr))
 for x in cap.outputs:out.append(nbf.v4.new_output('display_data',data=x.data,metadata=x.metadata))
 nb.cells.append(nbf.v4.new_code_cell(code,execution_count=i,outputs=out))
nbf.write(nb,D/'experiment.ipynb')
H=D/'handoff';assert not H.exists();H.mkdir()
files=['outcome.md','protocol.md','start.utc','C-prereg.utc','C-freeze.utc',*locks,'section-qualification.json','atlas-chart-qualification.json','C-atlas-fit.json','C-native-export.json','eval-native-export.json','evaluation-new/result.json','evaluation-historical-C/result.json','atlas-diagnosis.json','stock-config.json','stock.json','run-receipt.json','experiment.ipynb',*assets]
files += [x.name for x in D.glob('*.py')]+['viewer.mjs']+[x.name for x in D.glob('*.log')if not x.name.endswith('.chrome.log')]
for n in sorted(set(files)):
 p=H/n;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(D/n,p)
(H/'SHA256SUMS').write_text(''.join(f'{sha(x)}  {x.relative_to(H)}\n' for x in sorted(H.rglob('*'))if x.is_file()))
print('manifest',sha(H/'SHA256SUMS'),'files',len((H/'SHA256SUMS').read_text().splitlines()),'reader',sha(D/'experiment.ipynb'),'receipt',sha(D/'run-receipt.json'),'wall',r['wallElapsedSeconds'])
