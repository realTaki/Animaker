from source import *
from basis import lock
import shutil,datetime,nbformat as nbf
from nbclient import NotebookClient
r=J(D/'result.json');q=J(D/'qualification.json');a=J(D/'candidate-receipt.json');s=J(D/'held-render/receipt.json')
assert S(D/'result.json')=='70ac7f368accf59a22ede6b7fee0297b77cfe3a7683ab41481a78bf8c09f976f'
assert S(D/'held-render/receipt.json')=='7b21265d499c34ac9fcc9f8d6ff1f3e3ae69a39361d15222ca18a782938e8fb2'
for k in ('prereg.sha256','source-qualification.sha256','source-dependencies.sha256','run-dependencies.sha256','candidate-freeze.sha256'):lock(k)
assert all(sum(z['gates'].values())==3 and not z['strictPass']for z in r['arms'].values())and sum(r['comparativeB'].values())==2
for role in cfg()['roles']:
 assert S(s61.paths(role)['native'])==s61.PINS[role]['native']
 for row in r['roles'][role]['actualHeldCases']:
  for arm,v in row['arms'].items():
   key=f'{role}-{arm}-{row["case"]["id"]}';assert S(D/'private-evaluation'/f'{key}.npz')==v['actualNativePosePrivateEvidenceSHA256']
for k,v in s['actualFrameNPZSHA256'].items():assert S(D/'held-render'/f'{k}.npz')==v
for k,v in s['actualLoadedWeightSHA256'].items():assert S(D/'held-render'/f'{k}-loaded-W.bin')==v
d={'scope':'Exact executed source-safe actual Q9/e89 native source-known lossy rank10 representation; private raw original/candidate models/maps/world/pose arrays retained, scalar code and actual CC0-derived boards only.','startUTC':(D/'start.utc').read_text().strip(),'preregUTC':(D/'prereg.utc').read_text().strip(),'candidateFreezeUTC':(D/'candidate-freeze.utc').read_text().strip(),'readerSealUTC':datetime.datetime.now(datetime.timezone.utc).isoformat(),'sourceQualificationSHA256':S(D/'qualification.json'),'actualPreregSHA256':S(D/'prereg.sha256'),'actualCandidateFreezeSHA256':S(D/'candidate-freeze.sha256'),'actualCandidateReceiptSHA256':S(D/'candidate-receipt.json'),'actualHeldStockReceiptSHA256':S(D/'held-render/receipt.json'),'actualResultSHA256':S(D/'result.json'),'actualStocksWallS':s['wallSeconds'],'actualEvaluationWallS':r['evaluationWallSeconds'],'actualOriginalAndAllCandidateVerified':True,'actualAll42PrivateStockAndNativePoseArraysVerified':True,'visualReaderPersonallyInspected':True,'actualFigures':{f:S(D/f)for f in ['actual-physique-basis-all.jpg','actual-physique-basis-controls.jpg','actual-physique-basis-crossing.jpg','actual-physique-basis-crossing-zoom.jpg']},'witnessSHA256':S(D/'witness.json'),'actualZoomReceiptSHA256':S(D/'zoom-witness-receipt.json'),'presentationOnlyZoom':'original small witness board unchanged; exact 46x46 actual native source RGB pixel crop enlarged9x, fixed font argument before zoom image save, no rerun.','absolute':{k:z['gates']for k,z in r['arms'].items()},'comparative':r['comparativeB']}
dump(D/'run-receipt.json',d)
nb=nbf.v4.new_notebook(cells=[nbf.v4.new_markdown_cell((D/'outcome.md').read_text()),nbf.v4.new_code_cell('''from pathlib import Path
import json,hashlib
D=Path.cwd()
read=lambda n:json.loads((D/n).read_text())
sha=lambda n:hashlib.sha256((D/n).read_bytes()).hexdigest()
r=read("result.json"); q=read("qualification.json"); c=read("candidate-receipt.json"); run=read("run-receipt.json")
assert sha("result.json")==run["actualResultSHA256"]
assert sha("qualification.json")==run["sourceQualificationSHA256"]
assert sha("held-render/receipt.json")==run["actualHeldStockReceiptSHA256"]
print("Actual source qualification:")
for role,x in q["roles"].items():print(role,x["sourceChecks"],"actual selected bytes",x["actualSelectedOriginalPayloadBytes"])
print("Actual 42 held captures",'len=',len(read("held-render/receipt.json")["records"]))
for arm,x in r["arms"].items(): print(arm, sum(x["gates"].values()),"/7",x["gates"])
print("Comparative B",sum(r["comparativeB"].values()),"/4",r["comparativeB"])'''),nbf.v4.new_code_cell('''print("Actual reconstruction/pose/storage:")
for arm,a in r["arms"].items():
    print(arm, "mean relative RMS",a["macroControlRelativeActivePRMS"],"mean absolute active RMS mm",a["macroControlAbsoluteActivePRMSMm"],
          "off-region max mm",a["worstInactiveCandidatePAmplitudeMm"],"new strict pair occurrences",a["actualNewStrictPairOccurrences"])
for role,z in r["roles"].items():
    for arm,x in z["actualStorage"].items(): print(role,arm,"total GLB+map saved",x["actualCombinedBytesSaved"],"B")
print("First saved same-source-face witness:",read("witness.json")["actualPairStrictByArm"])'''),nbf.v4.new_code_cell('''from IPython.display import display, Image
for p,h in run["actualFigures"].items():
    assert sha(p)==h
    display(Image(filename=p))'''),nbf.v4.new_markdown_cell('''The exactly identified source assets and pinned prior e61 source-layout/path helpers are external authorized inputs. Original models, actual encoded models/maps and private native source/posed arrays remain private. Replay only in a new explicit scratch location with exact original hashes; the original result is immutable. The 58 retained native controls remain exact; the 40 mapped approximate controls require the external coefficient adapter and did not pass. No adoption; neither rank10 arm is a valid precision/collision-safe body-function library.''')])
nb.metadata.kernelspec={'display_name':'Python 3','language':'python','name':'python3'}
NotebookClient(nb,timeout=90,kernel_name='python3',resources={'metadata':{'path':str(D)}}).execute()
assert not any(x.get('output_type')=='error'for c in nb.cells if c.cell_type=='code'for x in c.outputs)
with (D/'experiment.ipynb').open('x')as f:nbf.write(nb,f)
files=['start.utc','registry-check.json','source-config.json','source.py','qualification-protocol.md','source-qualification.sha256','source-dependencies.sha256','qualify.py','qualification.log','qualification.json','protocol.md','held-config.json','basis.py','viewer-template.mjs','viewer-application-only.patch','viewer.mjs','viewer.bundle.js','capture.py','render_config.py','evaluate.py','run-dependencies.sha256','prereg.utc','prereg.sha256','candidate-freeze.utc','candidate-freeze.sha256','candidate-receipt.json','basis.log','held-render/receipt.json','capture.log','evaluation.log','result.json','boards.py','actual-physique-basis-all.jpg','actual-physique-basis-controls.jpg','actual-physique-basis-crossing.jpg','witness.json','zoom-existing-first.py','zoom_existing_witness.py','zoom-font-argument-only.patch','zoom-witness-receipt.json','actual-physique-basis-crossing-zoom.jpg','outcome.md','run-receipt.json','experiment.ipynb','seal.py']
dump(D/'actual-held-config-receipt.json',{'actualHeldRenderConfigSHA256':S(D/'held-render-config.json'),'scope':'Runtime generated config contains actual private coefficient map values; regenerate from frozen map files and render_config.py. Not included as raw payload.'})
files.append('actual-held-config-receipt.json')
o=D/'handoff';o.mkdir(exist_ok=False)
for f in files:
 p=o/f;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(D/f,p);assert S(p)==S(D/f)
(o/'SHA256SUMS').write_text(''.join(S(o/f)+'  '+f+'\n'for f in sorted(files)))
print('handoff',len(files),S(o/'SHA256SUMS'),'reader',S(o/'experiment.ipynb'),'receipt',S(o/'run-receipt.json'))
