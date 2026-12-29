from source import *
import shutil,datetime,nbformat as nbf
from nbclient import NotebookClient
r=J(D/'result.json');a=J(D/'candidate-receipt.json');q=J(D/'qualification.json')
assert S(D/'result.json')=='91139297c576c211056192abf7fcbeac24bd33be0a3715ffe2d137baebe781f6'
assert S(D/'held-render/receipt.json')=='d06117adc3f6c1b0494ab4db03ca1cd7dbba113d1e77b5d2c5e14b97391b0057'
for key in ['qualification-lock.sha256','source-dependencies.sha256','prereg.sha256','candidate-freeze.sha256']:
 for line in (D/key).read_text().splitlines():
  h,p=line.split(maxsplit=1);assert S(D/p)==h
assert sum(r['tiers']['U16']['gates'].values())==7 and sum(r['tiers']['U8']['gates'].values())==3
for ro,(p,h,_) in SOURCE.items():assert S(p)==h
for where in ['source-render','held-render']:
 z=J(D/where/'receipt.json')
 for k,v in z['actualFrameNPZSHA256'].items():assert S(D/where/f'{k}.npz')==v
 for k,v in z['actualLoadedUVFileSHA256'].items():assert S(D/where/k)==v
d={'scope':'Exact executed source-only handoff; private original/candidate GLBs, native RGBA/world/UV binary arrays retained locally; pinned hashes/receipts and real owned/CC0 boards only in package.','startedUTC':(D/'start.utc').read_text().strip(),'preregUTC':(D/'prereg.utc').read_text().strip(),'candidateFreezeUTC':(D/'candidate-freeze.utc').read_text().strip(),'sealUTC':datetime.datetime.now(datetime.timezone.utc).isoformat(),'sourceQualificationSHA256':S(D/'qualification.json'),'sourceRawQualificationSHA256':S(D/'raw-qualification.json'),'sourceStockSHA256':S(D/'source-render/receipt.json'),'preheldLockSHA256':S(D/'prereg.sha256'),'candidateFreezeSHA256':S(D/'candidate-freeze.sha256'),'candidateReceiptSHA256':S(D/'candidate-receipt.json'),'resultSHA256':S(D/'result.json'),'actualHeldStockSHA256':S(D/'held-render/receipt.json'),'actualAllBoardSHA256':S(D/'actual-active-uv-all.jpg'),'actualCompactBoardSHA256':S(D/'actual-active-uv-compact.jpg'),'actualSourceStockWallS':J(D/'source-render/receipt.json')['wallSeconds'],'actualHeldStockWallS':J(D/'held-render/receipt.json')['wallSeconds'],'actualEvalWallS':r['actualEvaluationWallSeconds'],'actualOriginalAndCandidateSavesVerified':True,'actualOriginalRoleSources':{k:{'originalSHA256':v[1],'sourceBytes':v[0].stat().st_size}for k,v in SOURCE.items()},'result':{k:v['gates']for k,v in r['tiers'].items()},'sourceCodeCorrection':'before source lock actual esbuild syntax repair; final compile/lock exact.','presentationOnlyCorrection':'unavailable font pathname repaired after immutable result, no image input/score changes.','visualReaderReviewed':True}
old=J(D/'run-receipt.json');assert all(old[k]==v for k,v in d.items()if k!='sealUTC');d=old
nb=nbf.v4.new_notebook(cells=[nbf.v4.new_markdown_cell((D/'outcome.md').read_text()),nbf.v4.new_code_cell('''from pathlib import Path
import json, hashlib
D=Path.cwd()
read=lambda n:json.loads((D/n).read_text())
sha=lambda n:hashlib.sha256((D/n).read_bytes()).hexdigest()
r=read("result.json"); q=read("qualification.json"); c=read("candidate-receipt.json"); run=read("run-receipt.json")
assert sha("result.json")==run["resultSHA256"] and sha("qualification.json")==run["sourceQualificationSHA256"]
assert sha("held-render/receipt.json")==run["actualHeldStockSHA256"]
print("source",q["checks"],"actual held captures",len(read("held-render/receipt.json")["records"]))
print("fixed gates per tier, independently evaluated:")
for arm,z in r["tiers"].items():
    print(arm, sum(z["gates"].values()),"/",len(z["gates"]),z["gates"])'''),nbf.v4.new_code_cell('''print("Actual whole GLB bytes / selected UV view payload")
for role,row in c["roles"].items():
    for arm,t in row.items():
        uv=[z["actualUVFidelity"] for z in t["actualSelectedRows"]]
        print(role,arm,"saved",t["actualWholeFileBytesSaved"],"bytes (",round(t["actualWholeFileBytesSaved"]/t["actualSourceBytes"]*100,6),"%)",
            "max texel",max(max(z["effectiveTexelMaxAbsByAxis"]) for z in uv),
            "new collapse/reverse",sum(z["newCollapseCount"] for z in uv),sum(z["newFlipCount"] for z in uv))
print("Actual stock max per-tier qualified visible owner color, mapped normals:")
for arm,z in r["tiers"].items():
    print(arm,z["actualQualifiedVisibleOwnerCaseCount"],"qualified",z["actualWorstVisibleOwnerRGBMAE255"],
          z["actualWorstVisibleOwnerRGBP95Abs255"],z["actualWorstMappedNormalRMSDeg"],z["actualWorstMappedNormalP95Deg"])'''),nbf.v4.new_code_cell('''from IPython.display import display,Image
for p,key in [("actual-active-uv-compact.jpg","actualCompactBoardSHA256"),("actual-active-uv-all.jpg","actualAllBoardSHA256")]:
    assert sha(p)==run[key]
    display(Image(filename=p))'''),nbf.v4.new_markdown_cell('''Replay requires the exactly identified authorized original native assets and pinned PHX dependencies; raw original/candidate/native captures not included in this source-safe archive. The source-only qualification and prospective lock preceded any candidate. Do not rerun on the stored first result; create an isolated directory to replay. Generated renderer bundle is exact pinned code build, not a model. Actual native and texture source identity must be verified before applying the optional encoder. No default adoption.''')])
nb.metadata.kernelspec={'display_name':'Python 3','language':'python','name':'python3'}
NotebookClient(nb,timeout=90,kernel_name='python3',resources={'metadata':{'path':str(D)}}).execute()
assert not any(o.get('output_type')=='error'for cell in nb.cells if cell.cell_type=='code'for o in cell.outputs)
with (D/'experiment.ipynb').open('x')as f:nbf.write(nb,f)
files=['start.utc','registry-check.json','config.json','source.py','qualify-protocol.md','qualify_raw.py','qualify_stock.py','source-dependencies.sha256','qualification-lock.sha256','qualification-raw.log','raw-qualification.json','source-render-config.json','qualification-stock-capture.log','qualification-stock.log','qualification.json','source-render/receipt.json','viewer-prelock-syntax.mjs','viewer-prelock-syntax.patch','viewer.mjs','viewer.bundle.js','capture.py','protocol.md','held-config.json','prereg.utc','prereg.sha256','quantize.py','render_config.py','evaluate.py','quantize.log','candidate-freeze.utc','candidate-freeze.sha256','candidate-receipt.json','held-render-config.json','held-render/receipt.json','capture.log','evaluation.log','result.json','boards-first.py','board-first-error.txt','board-font-only.patch','boards.py','actual-active-uv-all.jpg','actual-active-uv-compact.jpg','outcome.md','run-receipt.json','experiment.ipynb','seal.py','seal-first.py','seal-kernel-recovery.patch','seal-kernel-recovery.txt']
o=D/'handoff';o.mkdir(exist_ok=False)
for f in files:
 p=o/f;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(D/f,p);assert S(p)==S(D/f)
(o/'SHA256SUMS').write_text(''.join(S(o/f)+'  '+f+'\n' for f in sorted(files)))
print('handoff',len(files),S(o/'SHA256SUMS'),'notebook',S(o/'experiment.ipynb'),'receipt',S(o/'run-receipt.json'))
