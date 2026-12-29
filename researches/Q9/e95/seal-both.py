from pathlib import Path
import sys,shutil,datetime,json,hashlib,nbformat as nbf
from nbclient import NotebookClient
D=Path(__file__).resolve().parent;ROOT=D.parent
S=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def J(p):return json.loads(Path(p).read_text())
def dump(p,v):
 with Path(p).open('x')as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')
def verify(manifest,base):
 for l in Path(manifest).read_text().splitlines():
  h,f=l.split(maxsplit=1);assert S(base/f)==h
def nbexec(cells,cwd,out):
 nb=nbf.v4.new_notebook(cells=cells);nb.metadata.kernelspec={'display_name':'Python 3','language':'python','name':'python3'}
 NotebookClient(nb,timeout=90,kernel_name='python3',resources={'metadata':{'path':str(cwd)}}).execute()
 assert not any(o.get('output_type')=='error'for c in nb.cells if c.cell_type=='code'for o in c.outputs)
 with out.open('x')as f:nbf.write(nb,f)
def packet(src,out,files):
 out.mkdir(exist_ok=False)
 for name in files:
  p=out/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src/name,p);assert S(p)==S(src/name)
 (out/'SHA256SUMS').write_text(''.join(S(out/f)+'  '+f+'\n'for f in sorted(files)));verify(out/'SHA256SUMS',out)
 return S(out/'SHA256SUMS')
# Original E94 source STOP immutable original stage pack; separate finalized reader does not alter original stop manifest.
orig=ROOT/'original-stop-handoff';assert S(orig/'SHA256SUMS')=='22df56e09365be2a816b6e98f40b7b7ba43dfcad04c8bb8311c46346f121d258';verify(orig/'SHA256SUMS',orig)
assert S(ROOT/'qualification.json')=='cb282313e30dd63e14cf126de7c43a28f8da5f8578e75a7ade7d6368cf265ec1';q=J(ROOT/'qualification.json');assert not q['qualified'] and sum(q['checks'].values())==5
assert S(ROOT/'private-source/source-lineage-and-observation.npz')==q['actualPrivateQualificationSourceEvidenceSHA256']
rootfiles=[l.split(maxsplit=1)[1]for l in (orig/'SHA256SUMS').read_text().splitlines()]
stop_reader=ROOT/'experiment.ipynb'
nbexec([nbf.v4.new_markdown_cell((ROOT/'original-stop.md').read_text()),nbf.v4.new_code_cell('''import json,hashlib
from pathlib import Path
q=json.loads(Path("qualification.json").read_text())
assert hashlib.sha256(Path("qualification.json").read_bytes()).hexdigest()=="cb282313e30dd63e14cf126de7c43a28f8da5f8578e75a7ade7d6368cf265ec1"
print("Actual chart",q["actualNativeSourcePatchV"],q["actualNativeSourcePatchT"],q["actualSourceOrderedRims"],"Euler",q["actualNativeOrientedEuler"])
print("Actual first hits",q["actualPerCameraVisibleSourceVertices"],"union",q["actualObservedUnionVertices"],"never visible",q["actualNeverVisibleVertices"])
print("Original source qualification",sum(q["checks"].values()),"/6",q["checks"],"STOP",not q["qualified"])'''),nbf.v4.new_code_cell('''from IPython.display import Image,display
assert hashlib.sha256(Path("actual-original-qualification.jpg").read_bytes()).hexdigest()=="a5003533a36ec1c11302faebb06bd5b73de456a533e08192da9d76b1d8e64190"
display(Image(filename="actual-original-qualification.jpg"))'''),nbf.v4.new_markdown_cell('''No original candidate or held data. Subsequent distinct Q9/e95 uses the fixed 96 already-observed anchors to interpolate 646 unprovided-but-potentially-visible native positions; original hidden support STOP remains unchanged.''')],ROOT,stop_reader)
o94=ROOT/'e94-handoff';o94.mkdir(exist_ok=False)
for f in rootfiles:shutil.copy2(orig/f,o94/f)
shutil.copy2(orig/'SHA256SUMS',o94/'original-stop-input.sha256');shutil.copy2(stop_reader,o94/'experiment.ipynb');f94=sorted(p.name for p in o94.iterdir())
(o94/'SHA256SUMS').write_text(''.join(S(o94/f)+'  '+f+'\n'for f in f94));verify(o94/'SHA256SUMS',o94);print('e94 final',len(f94),S(o94/'SHA256SUMS'),S(stop_reader),flush=True)
# Separate e95 actual result immutable.
r=J(D/'result.json');s=J(D/'held-render/receipt.json');a=J(D/'candidate-receipt.json')
assert S(D/'result.json')=='24b07a02a2b7bb3575ee055d429d81f71cad868a34b189c1c8a5928086d49004'and S(D/'held-render/receipt.json')=='666ef8623eac4c9cbdfbe660e1a180d114da07b9b42d593390ab73d20a01237e'
for n in ('prereg.sha256','geometry-freeze.sha256','candidate-freeze.sha256','run-dependencies.sha256'):verify(D/n,D)
assert [sum(r['arms'][i]['gates'].values())for i in ('A','B')]==[2,3]and all(r['comparativeB'].values())
for f,h in s['actualFrameNPZSHA256'].items():assert S(D/'held-render'/f'{f}.npz')==h
for f,h in s['actualLoadedWeightSHA256'].items():assert S(D/'held-render'/f'{f}-loaded-W.bin')==h
for row in r['actualSixHeldObservations']:
 for arm,v in row['arms'].items():assert S(D/'private-evaluation'/f'{arm}-{row["case"]["id"]}.npz')==v['actualPrivateEvidenceSHA256']
w=J(D/'seam-witness.json');assert S(D/'actual-e95-seam-witness.jpg')==w['actualBoardSHA256'];labels=J(D/'presentation-label-receipt.json')
for k,v in labels.items():assert S(D/k)==v['originalSHA256'] and S(D/(Path(k).stem+'-corrected.jpg'))==v['correctedSHA256']
rec={'scope':'Separate Q9/e95 source-safe actual sparse native branch interpolation; original e94 hidden-support qualification STOP unchanged. Private raw source/candidate geometry/model/source anchor packet and frame/pose arrays omitted.','originalE94SourceQualificationSHA256':S(ROOT/'qualification.json'),'originalE94STOPManifestSHA256':S(orig/'SHA256SUMS'),'originalE94FinalReaderManifestSHA256':S(o94/'SHA256SUMS'),'actualSeparateRegistryReceiptSHA256':S(D/'separate-registry-receipt.json'),'preregSHA256':S(D/'prereg.sha256'),'actualInputReceiptSHA256':S(D/'input-receipt.json'),'actualGeometryFreezeSHA256':S(D/'geometry-freeze.sha256'),'actualNativeCandidateFreezeSHA256':S(D/'candidate-freeze.sha256'),'actualStockReceiptSHA256':S(D/'held-render/receipt.json'),'actualResultSHA256':S(D/'result.json'),'actualAll18PrivateStockAndPoseArraysVerifiedExact':True,'actualSourceOriginalStopUnchanged':True,'actualNativeStockWallSeconds':s['wallSeconds'],'actualGeometrySolvesWallSeconds':{k:v['actualSolveWallSeconds']for k,v in J(D/'fit-output/fit-receipt.json')['arms'].items()},'actualEvaluationWallSeconds':r['actualEvaluationWallSeconds'],'sealUTC':datetime.datetime.now(datetime.timezone.utc).isoformat(),'actualBoards':{k:S(D/k)for k in ['actual-e95-all-views-corrected.jpg','actual-e95-compact-depth-corrected.jpg','actual-e95-seam-witness.jpg']},'actualFirstBoardsPreserved':{k:S(D/k)for k in ['actual-e95-all-views.jpg','actual-e95-compact-depth.jpg']},'actualSeamWitnessSHA256':S(D/'seam-witness.json'),'actualPresentationLabelReceiptSHA256':S(D/'presentation-label-receipt.json'),'actualPersonallyViewedBoards':True,'absolute':{k:x['gates']for k,x in r['arms'].items()},'comparative':r['comparativeB']}
dump(D/'run-receipt.json',rec)
nbexec([nbf.v4.new_markdown_cell((D/'outcome.md').read_text()),nbf.v4.new_code_cell('''import json,hashlib
from pathlib import Path
read=lambda n:json.loads(Path(n).read_text())
sha=lambda n:hashlib.sha256(Path(n).read_bytes()).hexdigest()
r=read("result.json"); q=read("source-qualification-original.json"); i=read("input-receipt.json"); run=read("run-receipt.json")
assert sha("result.json")==run["actualResultSHA256"] and sha("held-render/receipt.json")==run["actualStockReceiptSHA256"]
print("Original e94 STOP",q["qualified"],"actual never visible",q["actualNeverVisibleVertices"])
print("e95 same true anchors",i["actualOriginalVisibleAnchorsRetained"],"rim",i["actualFixedRimPositionsCount"],"unprovided but potentially visible",i["actualUnprovidedInteriorCount"])
for arm,a in r["arms"].items():print(arm,sum(a["gates"].values()),"/7",a["gates"])
print("Comparative B",sum(r["comparativeB"].values()),"/5",r["comparativeB"])'''),nbf.v4.new_code_cell('''for arm,x in r["arms"].items():
    print(arm,"omitted raw RMS mm",x["actualOmitted646RawRMSMm"],"held worst shape RMS mm",x["actualWorstCaseHeldLocalRMSMm"],
          "seam worst p95",x["actualWorstSeamP95Deg"],"visible local depth MAE mm",x["actualWorstLocalDepthMAEMm"],
          "new strict",x["actualNewStrictPairOccurrences"],"facing reverse occurrences",x["actualSourceFacingReversalOccurrences"])
print("Actual 84 seam edge maximum B witness",read("seam-witness.json"))'''),nbf.v4.new_code_cell('''from IPython.display import Image,display
for p,h in run["actualBoards"].items():
    assert sha(p)==h
    display(Image(filename=p))'''),nbf.v4.new_markdown_cell('''Exact original source/qualifier, private anchor packet, candidate GLBs, raw pose arrays remain external authorized original inputs. Original e94 STOP remains separate. Replay must use exact authorized sources and sanitized fixed anchor output checks; native geometry is not a general hidden reconstruction algorithm. The two actual models were generated once; new comparison requires separate prospective scope.''')],D,D/'experiment.ipynb')
files=['separate-registry-receipt.json','source-qualification-original.json','original-stop-manifest.sha256','prepare-input-prelock-error.py','prelock-path-only.patch','prepare-input.py','input-receipt.json','protocol.md','held-config.json','fit.py','export.py','viewer-template.mjs','viewer-diagnostic-turns.patch','viewer.mjs','viewer.bundle.js','capture.py','render_config.py','evaluate.py','prereg.utc','prereg.sha256','run-dependencies.sha256','geometry-freeze.utc','geometry-freeze.sha256','fit-output/fit-receipt.json','fit.log','candidate-freeze.utc','candidate-freeze.sha256','candidate-receipt.json','export.log','held-render-config.json','held-render/receipt.json','capture.log','evaluation.log','result.json','boards.py','board-labels-only.py','presentation-label-receipt.json','actual-e95-all-views.jpg','actual-e95-all-views-corrected.jpg','actual-e95-compact-depth.jpg','actual-e95-compact-depth-corrected.jpg','actual-e95-seam-witness.jpg','seam-witness.json','outcome.md','run-receipt.json','experiment.ipynb','seal-both.py']
out=D/'handoff';h=packet(D,out,files);print('e95 final',len(files),h,S(D/'experiment.ipynb'),S(D/'run-receipt.json'),flush=True)
