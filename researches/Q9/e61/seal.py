"""Source-safe final reader and seal. Actual original/candidate GLBs and per-frame/private geometry stay local."""
from source import *
from quantize import check_lock
from datetime import datetime,timezone
import os,shutil
import nbformat as nbf
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
for h in ('prereg.sha256','candidate-freeze.sha256','dependency-pins.sha256'):check_lock(h)
r=J(D/'result.json');b=J(D/'held-render/receipt.json');q=J(D/'qualification.json');c=J(D/'candidate-receipt.json');t=J(D/'tiny-diagnostic.json')
assert r['actualPreregSHA256']==S(D/'prereg.sha256') and r['actualCandidateFreezeSHA256']==S(D/'candidate-freeze.sha256')and r['actualSourceQualificationSHA256']==S(D/'qualification.json')and r['actualStockCaptureReceiptSHA256']==S(D/'held-render/receipt.json')and t['actualCandidateFreezeSHA256']==S(D/'candidate-freeze.sha256')
assert all(v['passed']==v['total']==7 and v['strictPass']for v in r['perPrecisionGates'].values())
for role in cfg()['roleOrder']:
    assert S(paths(role)['native'])==PINS[role]['native']==b['inputSHA256'][role+'-F32']
    for arm in ('U8','U16'):assert S(D/'candidates'/f'{role}-{arm}.glb')==c['roles'][role][arm]['candidateSHA256']==b['inputSHA256'][f'{role}-{arm}']
    for row in r['roles'][role]['actualCaseRows']:
        for arm,v in row['arms'].items():assert S(D/'private-evaluation'/f'{role}-{arm}-{row["case"]["id"]}.npz')==v['actualPrivateGeometryWitnessSHA256']
assert len(b['actualFrameNPZSHA256'])==42 and len(b['actualLoadedWeightSHA256'])==6
for name,h in b['actualFrameNPZSHA256'].items():assert S(D/'held-render'/f'{name}.npz')==h
for name,h in b['actualLoadedWeightSHA256'].items():assert S(D/'held-render'/f'{name}-loaded-W.bin')==h
board=['actual-weight-precision-compact.jpg','actual-weight-precision-all.jpg','actual-weight-precision-witness.jpg']
first_boards=['actual-weight-precision-compact-first.jpg','actual-weight-precision-witness-first.jpg']
U=lambda p:datetime.fromtimestamp((D/p).stat().st_mtime,timezone.utc).isoformat()
end=datetime.now(timezone.utc);start=(D/'start.utc').read_text().strip()
receipt={'id':'Q9/e61 native skin-weight normalized integer precision','disposition':'U8 and U16 independently 7/7 scoped actual technical passes with exact original positive/zero support, fewer selected weight storage bytes, max native P .269633/.000981mm. Source inherent contacts not cleared; zero new native source physical pairs or degenerates in all fourteen comparisons per precision. No production/default or general performance claim.','actualSourceSHA256':{role:PINS[role]['native']for role in cfg()['roleOrder']},'actualCandidateSHA256':{role:{arm:v['candidateSHA256']for arm,v in row.items()}for role,row in c['roles'].items()},'actualQualificationSHA256':S(D/'qualification.json'),'actualPreregSHA256':S(D/'prereg.sha256'),'actualCandidateFreezeSHA256':S(D/'candidate-freeze.sha256'),'actualCandidateReceiptSHA256':S(D/'candidate-receipt.json'),'actualFinalResultSHA256':S(D/'result.json'),'actualTinyDiagnosticSHA256':S(D/'tiny-diagnostic.json'),'actualOrdinaryNativeReceiptSHA256':S(D/'held-render/receipt.json'),'actualBoardSHA256':{p:S(D/p)for p in board},'actualFirstPresentationSHA256':{p:S(D/p)for p in first_boards},'actualPresentationOnlyLabelPatchSHA256':S(D/'board-labels-only.patch'),'actualPresentationOnlyFixNote':'First actual board images retained; relabeled near-zero P95 with meaningful digits and worst-vertex label common across arms, same fixed crop, no re-render or metrics. Board JSON witness unchanged; tuple/list serializer comparison corrected only in post-result presentation script. All original 42 captures and native results hash exact.','actualWholeFileReductionPercent':{role:{arm:100*v['actualWholeSavedBytes']/v['sourceBytes']for arm,v in row.items()}for role,row in c['roles'].items()},'actualFixedRoleCaseCount':14,'actualNativeWorldRenderCaptureCount':42,'actualWholeStrictSampleChecks':42,'actualAllPrivateNativeFramesWeightsGeometryHashesVerified':True,'actualSourceSafeVisualReview':'Personally viewed actual source/precision compact and normal witness boards, graphics near-identical and no visible pose/shape degradation at shown resolution. Normal crop red dot projects same source vertex and does not assert visibility depth.','startUTC':start,'qualificationUTC':U('qualification.json'),'preregUTC':(D/'prereg.utc').read_text().strip(),'candidateFreezeUTC':(D/'candidate-freeze.utc').read_text().strip(),'captureUTC':U('held-render/receipt.json'),'resultUTC':U('result.json'),'endUTC':end.isoformat(),'actualWallElapsedSeconds':(end-datetime.fromisoformat(start.replace('Z','+00:00'))).total_seconds(),'actualMeasuredStageWallSeconds':{'qualifyPackAndVerifyCandidates':c['wallSeconds'],'ordinaryStockNativeCapture':b['wallSeconds'],'directNativeWholeStrictAndScoring':r['actualDirectAndPhysicalEvaluationWallSeconds']},'actualMeasuredDirectCPUSeconds':r['actualDirectAndPhysicalCPUSeconds']}
dump(D/'run-receipt.json',receipt)
nb=nbf.v4.new_notebook();nb.metadata['kernelspec']={'display_name':'Python 3','language':'python','name':'python3'}
nb.cells=[nbf.v4.new_markdown_cell((D/'outcome.md').read_text())]
codes=[
"""from pathlib import Path
import hashlib,json
from IPython.display import Image,display
P=Path('.');J=lambda f:json.loads((P/f).read_text());r=J('result.json');q=J('qualification.json');s=J('run-receipt.json');c=J('candidate-receipt.json');t=J('tiny-diagnostic.json')
assert hashlib.sha256((P/'result.json').read_bytes()).hexdigest()==s['actualFinalResultSHA256']
def show(n):
 assert hashlib.sha256((P/n).read_bytes()).hexdigest()==s['actualBoardSHA256'][n]
 display(Image(filename=str(P/n)))
print(s['disposition'])
print('Source actual qualification:',q)
print('Actual strict per precision:',r['perPrecisionGates'])""",
"""print('Actual storage and precision:',c['roles'])
print('Whole native file reduction percentages:',s['actualWholeFileReductionPercent'])
print('Actual tiny-weight support/inflation:',t['roles'])
print('Ordinary native actual loader weight representations:',{k:v['actualLoadedWeights'] for k,v in r['roles'].items()})
show('actual-weight-precision-compact.jpg')""",
"""for role,v in r['roles'].items():
 print(role, 'distinct source states:', v['actualDistinctSourcePhysicalGeometryHashes'])
 for row in v['actualCaseRows']:
  print(row['case']['id'], {a:{'maxMm':m['actualRawWorldErrorMm']['max'],'P95Mm':m['actualRawWorldErrorMm']['P95'],'strict':m['actualStrictOriginalFacePairCount'],'new':m['actualSourceRelativeNewPairCount'],'lost':m['actualSourceRelativeLostPairCount'],'normalMaxDeg':m['actualDirectCornerNormalError']['maxDegrees'],'IoU':m['actualImage']['maskIoU']} for a,m in row['arms'].items()})
show('actual-weight-precision-all.jpg')
show('actual-weight-precision-witness.jpg')
print('Witness identities:',J('board-witness.json'))
print('Final receipt:',s)"""]
sh=InteractiveShell.instance();os.chdir(D)
for i,code in enumerate(codes,1):
 with capture_output(stdout=True,stderr=True,display=True) as cap:v=sh.run_cell(code,store_history=False)
 assert v.error_before_exec is None and v.error_in_exec is None
 out=[]
 if cap.stdout:out.append(nbf.v4.new_output('stream',name='stdout',text=cap.stdout))
 if cap.stderr:out.append(nbf.v4.new_output('stream',name='stderr',text=cap.stderr))
 for o in cap.outputs:out.append(nbf.v4.new_output('display_data',data=o.data,metadata=o.metadata))
 nb.cells.append(nbf.v4.new_code_cell(code,execution_count=i,outputs=out))
nbf.write(nb,D/'experiment.ipynb');H0=D/'handoff';H0.mkdir(exist_ok=False)
files=['outcome.md','protocol.md','config.json','registry-check.json','start.utc','prereg.sha256','prereg.utc','dependency-pins.sha256','qualification.json','qualification.log','source.py','qualify.py','quantize.py','quantize.log','render_config.py','viewer.mjs','viewer.bundle.js','capture.py','capture.log','candidate-freeze.sha256','candidate-freeze.utc','candidate-receipt.json','evaluate.py','evaluation.log','held-render/receipt.json','result.json','tiny_diagnostic.py','tiny-diagnostic.json','tiny-diagnostic.log','boards.py','boards-first.py','board-labels-only.patch','board-witness.json','board-witness-first.json','seal.py','run-receipt.json','experiment.ipynb',*board,*first_boards]
for f in sorted(set(files)):(H0/f).parent.mkdir(exist_ok=True,parents=True);shutil.copy2(D/f,H0/f)
(H0/'SHA256SUMS').write_text(''.join(f'{S(p)}  {p.relative_to(H0)}\n'for p in sorted(H0.rglob('*'))if p.is_file()))
print('manifest',S(H0/'SHA256SUMS'),'files',len((H0/'SHA256SUMS').read_text().splitlines()),'reader',S(D/'experiment.ipynb'),'receipt',S(D/'run-receipt.json'),'wall',receipt['actualWallElapsedSeconds'])
