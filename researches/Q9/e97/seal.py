from source import *
import shutil,datetime,nbformat as nbf
from nbclient import NotebookClient
r=J(D/'result.json');q=J(D/'qualification.json');a=J(D/'candidate-receipt.json');s=J(D/'held-render/receipt.json')
assert S(D/'result.json')=='92d0095e7d260e9be12baeb29140b0815f9c5af0e1eef0920e0e3739127c9723'
assert S(D/'held-render/receipt.json')=='601d42d94e5f96c476c0e99b5af71883619e2700b70d7e99321394837d186314'
assert S(D/'qualification.json')=='0a8bf1e02c689879c9ae02374b463f50d490c195bb512048eb1e467fc120cf7c'
for k in ('source-qualification.sha256','source-dependencies.sha256','prereg.sha256','run-dependencies.sha256','geometry-freeze.sha256','export-recovery.sha256','candidate-freeze.sha256'):lock(k)
assert [sum(r['arms'][x]['gates'].values())for x in ('A','B')]==[2,3]and all(r['comparativeB'].values())
assert S(s61.paths('PC')['native'])==s61.PINS['PC']['native']
assert (D/'candidates-first-failed/A.glb').stat().st_size==0 and len(list((D/'candidates-first-failed').iterdir()))==1
for k,v in s['actualFrameNPZSHA256'].items():assert S(D/'held-render'/f'{k}.npz')==v
for k,v in s['actualLoadedWeightSHA256'].items():assert S(D/'held-render'/f'{k}-loaded-W.bin')==v
for row in r['actualSixHeldObservations']:
 for arm,x in row['arms'].items():assert S(D/'private-evaluation'/f'{arm}-{row["case"]["id"]}.npz')==x['actualPrivateEvidenceSHA256']
w=J(D/'seam-witness.json');lbl=J(D/'section-label-clarification.json');assert S(D/'actual-e97-seam-witness.jpg')==w['actualBoardSHA256'];assert S(D/'actual-e97-native-sections.jpg')==lbl['actualOriginalBoardSHA256']and S(D/'actual-e97-native-sections-corrected.jpg')==lbl['actualCorrectedBoardSHA256']
f0=J(D/'fit-output/profile-fit-receipt.json');g0=J(D/'fit-output/geometry-receipt.json')
rec={'scope':'Actual Q9/e97 source-aware calf geometry, no hidden radial source P in fitter; native original all source controls retained, private source/candidate geometry, input and pose arrays not copied; scalar receipts, code and real CC0 derived visual only.','startUTC':(D/'start.utc').read_text().strip(),'preregUTC':(D/'prereg.utc').read_text().strip(),'geometryFreezeUTC':(D/'geometry-freeze.utc').read_text().strip(),'candidateFreezeUTC':(D/'candidate-freeze.utc').read_text().strip(),'sourceQualificationSHA256':S(D/'qualification.json'),'actualPreregSHA256':S(D/'prereg.sha256'),'actualGeometryFreezeSHA256':S(D/'geometry-freeze.sha256'),'actualExportRecoverySHA256':S(D/'export-recovery.sha256'),'actualCandidateFreezeSHA256':S(D/'candidate-freeze.sha256'),'actualOriginalSourceUnchanged':True,'actualAllPrivateStockAndPoseArraysVerified':True,'actualResultSHA256':S(D/'result.json'),'actualHeldStockSHA256':S(D/'held-render/receipt.json'),'actualStockWallSeconds':s['wallSeconds'],'actualEvaluationWallSeconds':r['actualEvaluationWallSeconds'],'actualProfileFitWallSeconds':{arm:sum(x['actualOptimizerWallSeconds']for x in v['rows'])for arm,v in f0['arms'].items()},'actualFirstExportFailureZeroBytesVerified':True,'actualProfileReceiptsSHA256':S(D/'fit-output/profile-fit-receipt.json'),'actualGeometryReceiptSHA256':S(D/'fit-output/geometry-receipt.json'),'actualPresentationLabelReceiptSHA256':S(D/'section-label-clarification.json'),'actualSeamWitnessSHA256':S(D/'seam-witness.json'),'actualFigures':{k:S(D/k)for k in ['actual-e97-all-held.jpg','actual-e97-compact-depth.jpg','actual-e97-native-sections-corrected.jpg','actual-e97-seam-witness.jpg']},'actualOriginalSectionBoardSHA256':S(D/'actual-e97-native-sections.jpg'),'actualPersonallyViewed':True,'sealUTC':datetime.datetime.now(datetime.timezone.utc).isoformat(),'absolute':{k:x['gates']for k,x in r['arms'].items()},'comparative':r['comparativeB']}
dump(D/'run-receipt.json',rec)
nb=nbf.v4.new_notebook(cells=[nbf.v4.new_markdown_cell((D/'outcome.md').read_text()),nbf.v4.new_code_cell('''from pathlib import Path
import hashlib,json
read=lambda n:json.loads(Path(n).read_text())
sha=lambda n:hashlib.sha256(Path(n).read_bytes()).hexdigest()
r=read("result.json");q=read("qualification.json");fit=read("fit-output/profile-fit-receipt.json");run=read("run-receipt.json")
assert sha("result.json")==run["actualResultSHA256"]and sha("held-render/receipt.json")==run["actualHeldStockSHA256"]
print("Real source qualification",q["checks"],"true chart",q["actualNativeChartV"],q["actualNativeChartT"],"rims",q["actualNativeRimCounts"],"observed interior",q["actualIsolatedVisibleInteriorUnion"])
for a,x in r["arms"].items():print(a,sum(x["gates"].values()),"/8",x["gates"])
print("Comparative B",sum(r["comparativeB"].values()),"/5",r["comparativeB"])'''),nbf.v4.new_code_cell('''for a,z in fit["arms"].items():
    print(a,"actual analytic observed fit error RMS/max mm",z["allSupportRMSMm"],z["allSupportMaxMm"])
    print(a,"actual unknown85 native same-index position RMS",r["arms"][a]["actual85UnknownRadialRawRMSMm"],"held native local world RMS",r["arms"][a]["actualWorstCaseHeldLocalRMSMm"],"source relative new proper",r["arms"][a]["actualNewStrictPairOccurrences"])
print("actual same original seam edge witness",read("seam-witness.json"))
print("Exact source original all85 observed but radial coordinates excluded from candidate input. Actual true source native chart and exact rim oracle.")'''),nbf.v4.new_code_cell('''from IPython.display import Image,display
for f,h in run["actualFigures"].items():
    assert sha(f)==h
    display(Image(filename=f))'''),nbf.v4.new_markdown_cell('''Original authorized CC0 source, prior native source layout and pinned canonical sampler source are required for replay. Original raw source/candidate/fit-input/pose data are not included. All source-only scalar and actual native readbacks fixed. Candidate no source model default; neither method absolute accepted.''')])
nb.metadata.kernelspec={'display_name':'Python 3','language':'python','name':'python3'}
NotebookClient(nb,timeout=90,kernel_name='python3',resources={'metadata':{'path':str(D)}}).execute()
assert not any(o.get('output_type')=='error'for cell in nb.cells if cell.cell_type=='code'for o in cell.outputs)
with (D/'experiment.ipynb').open('x')as f:nbf.write(nb,f)
files=['start.utc','registry-check.json','source-config.json','qualification-protocol.md','source.py','qualify.py','source-dependencies.sha256','source-qualification.sha256','qualification.log','qualification.json','native-joint-roster.json','held-config.json','protocol.md','fit_profile.py','sample-existing.ts','sample-existing.bundle.cjs','finalize_geometry.py','export-template.py','export-region-only.patch','export.py','export-recovered.py','export-import-only.patch','export-recovery.json','export-recovery.sha256','viewer.mjs','viewer.bundle.js','capture.py','render_config.py','evaluate-template.py','evaluation-region-gates.patch','evaluate.py','run-dependencies.sha256','prereg.utc','prereg.sha256','profile-fit.log','geometry-fit.log','fit-output/profile-fit-receipt.json','fit-output/geometry-receipt.json','geometry-freeze.utc','geometry-freeze.sha256','export.log','export-recovery.log','candidate-freeze.utc','candidate-freeze.sha256','candidate-receipt.json','held-render-config.json','held-render/receipt.json','capture.log','evaluation.log','result.json','boards.py','presentation-finish.py','section-label-clarification.json','sections-presentation-receipt.json','seam-witness.json','actual-e97-all-held.jpg','actual-e97-compact-depth.jpg','actual-e97-native-sections.jpg','actual-e97-native-sections-corrected.jpg','actual-e97-seam-witness.jpg','outcome.md','run-receipt.json','experiment.ipynb','seal.py']
O=D/'handoff';O.mkdir(exist_ok=False)
for k in files:
 f=O/k;f.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(D/k,f);assert S(f)==S(D/k)
(O/'SHA256SUMS').write_text(''.join(S(O/f)+'  '+f+'\n'for f in sorted(files)));print('handoff',len(files),S(O/'SHA256SUMS'),'reader',S(O/'experiment.ipynb'),'receipt',S(O/'run-receipt.json'))
