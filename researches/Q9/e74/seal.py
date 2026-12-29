"""Immutable source-safe handoff, verify existing bytes only (no reordering/rerender/native pose)."""
from source import *
from reorder import lock
from datetime import datetime,timezone
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
import nbformat as nbf,shutil,os
for n in ('qualification-lock.sha256','prereg.sha256','candidate-freeze.sha256'):lock(n)
for n in ('source-dependencies.sha256','assay-dependencies.sha256'):
 for line in (D/n).read_text().splitlines():
  h,p=line.split(maxsplit=1);assert S(Path(p))==h
r=J(D/'result.json');d=J(D/'direct-native.json');c=J(D/'candidate-receipt.json');g=J(D/'held-render/receipt.json');w=J(D/'pixel-witness.json')
assert r['passed']==5 and r['total']==7 and not r['strictPass'];assert r['actualCandidateFreezeSHA256']==S(D/'candidate-freeze.sha256') and r['actualStockCaptureSHA256']==S(D/'held-render/receipt.json') and r['actualNativeDirectSHA256']==S(D/'direct-native.json')and w['actualResultSHA256']==S(D/'result.json') and w['actualOriginalChangedPixels']==25 and w['diagnosticChangedPixelsWithOrderSwappedNearDepthPair']==0
rec={x['id']:x for x in g['records']};assert len(rec)==40 and set(rec)==set(g['actualFrameNPZSHA256'])
direct=0
for role,(p,h,*_)in SOURCE.items():
 assert S(p)==h==c['roles'][role]['actualOriginalSHA256'] and S(D/'candidates'/f'{role}.glb')==c['roles'][role]['actualCandidateSHA256'] and S(D/'private-permutations'/f'{role}.npz')==c['roles'][role]['actualPrivatePermutationDigest']
 for q in d['roles'][role]['actualDirectStates']:
  direct+=1;f=D/'private-direct'/f'{role}-{q["case"]["id"]}.npy';assert S(f)==q['actualPrivateWorldSHA256'] and H(np.load(f).tobytes())==q['actualCompleteOriginalWorldFloat64SHA256']
assert direct==20
for k,v in g['actualFrameNPZSHA256'].items():
 f=D/'held-render'/f'{k}.npz';assert S(f)==v
 with np.load(f)as z:
  assert H(z['world'].astype('<f4').tobytes())==rec[k]['actualGBufferHashes']['world'] and H(z['color'][::-1].copy().tobytes())==rec[k]['actualGBufferHashes']['color']
assert len(list((D/'held-render').glob('*.npz')))==40
end=datetime.now(timezone.utc);start=(D/'start.utc').read_text().strip()
summary={'id':'Q9/e74 actual opaque native triangle order cache locality','disposition':'Formal 5/7 reject: Willow 19.248% < locked20% and real standard native RGBA differs on 25 pixels in11/20 pairs. Exact original oriented face inverse identity and full world preserved; source-only ray diagnostic no confirmed geometric near tie. CPU simulated LRU/FIFO gains, not GPU performance.','sourceSHA256':{k:v[1]for k,v in SOURCE.items()},'candidateSHA256':{k:v['actualCandidateSHA256']for k,v in c['roles'].items()},'actualQualificationSHA256':S(D/'qualification.json'),'actualQualificationLockSHA256':S(D/'qualification-lock.sha256'),'actualPreregSHA256':S(D/'prereg.sha256'),'actualCandidateFreezeSHA256':S(D/'candidate-freeze.sha256'),'actualCandidateReceiptSHA256':S(D/'candidate-receipt.json'),'actualDirectNativeSHA256':S(D/'direct-native.json'),'actualStockCaptureSHA256':S(D/'held-render/receipt.json'),'actualResultSHA256':S(D/'result.json'),'actualPixelWitnessSHA256':S(D/'pixel-witness.json'),'actualBoardsSHA256':{f:S(D/f)for f in ('actual-cache-comparison-board.jpg','actual-native-all-poses.jpg','actual-order-pixel-witness.jpg')},'actualAllOriginalAndCandidateAndPermutationHashesVerified':True,'actualAll20DirectWorldAndAll40StockWorldRGBAPrivateHashesVerified':True,'actualNoRetunedCandidateOrNewRender':True,'actualSourceSpecificBuildWallSeconds':{k:v['actualRoleReorderWallSeconds']for k,v in r['roles'].items()},'actualLocalFullStockCaptureWallSeconds':g['wallSeconds'],'actualPresentationOnlyFontPatchSHA256':S(D/'board-font-only.patch'),'actualPresentationFirstFailure':'Initial post-result board script OSError cannot open resource; no output images created. Only installed alternate Liberation font and ASCII punctuation substituted, preserving actual result/frames/candidate.','actualPixelDiagnosticScope':'Existing saved rendered worlds and actual changed pixels only; 25 regular geometric subsamples per changed pixel and 2 micrometers nearest depth threshold; no supported same-owner reverse-order near-tie, actual driver MSAA/raster depth causality unknown.','startUTC':start,'prospectiveLockUTC':(D/'prereg.utc').read_text().strip(),'candidateFreezeUTC':(D/'candidate-freeze.utc').read_text().strip(),'finalNativeResultUTC':datetime.fromtimestamp((D/'result.json').stat().st_mtime,timezone.utc).isoformat(),'endUTC':end.isoformat(),'actualTotalWallSeconds':(end-datetime.fromisoformat(start.replace('Z','+00:00'))).total_seconds()}
dump(D/'run-receipt.json',summary)
nb=nbf.v4.new_notebook();nb.metadata['kernelspec']={'display_name':'Python 3','language':'python','name':'python3'};nb.cells=[nbf.v4.new_markdown_cell((D/'outcome.md').read_text())]
codes=[
"""from pathlib import Path
import hashlib,json
from IPython.display import Image,display
P=Path('.');J=lambda f:json.loads((P/f).read_text());H=lambda f:hashlib.sha256((P/f).read_bytes()).hexdigest()
r=J('result.json');s=J('run-receipt.json');w=J('pixel-witness.json');assert H('result.json')==s['actualResultSHA256']
print(s['disposition'])
for name,z in r['roles'].items():
 print(name,z['actualOriginalT'],'triangles; modeled LRU8/16/32,FIFO16',z['actualCacheMissesA'],'->',z['actualCacheMissesB'],'LRU16 gain',100*z['actualLRU16ReductionFraction'],'%; build',z['actualRoleReorderWallSeconds'],'s; exact RGBA',sum(x['actualRGBAExact']for x in z['actualCases']),'/5')
for k,v in r['gates'].items():print(k,v)
print('Source-only depth-order diagnostic:',w['actualOriginalChangedPixels'],'actual changed pixels;',w['diagnosticChangedPixelsWithOrderSwappedNearDepthPair'],'near-tie proxy witnesses. Not causal driver evidence.')""",
"""for n,h in s['actualBoardsSHA256'].items():assert H(n)==h
display(Image(filename='actual-cache-comparison-board.jpg'))
display(Image(filename='actual-order-pixel-witness.jpg'))
print('Actual source/candidate full native and stock hashes verified:',s['actualAll20DirectWorldAndAll40StockWorldRGBAPrivateHashesVerified'])""",
"""display(Image(filename='actual-native-all-poses.jpg'))
print('Exact source and candidate hashes:',s['sourceSHA256'],s['candidateSHA256'])
print('Actual run wall seconds:',s['actualTotalWallSeconds'])"""]
sh=InteractiveShell.instance();os.chdir(D)
for i,code in enumerate(codes,1):
 with capture_output(stdout=True,stderr=True,display=True)as cap:v=sh.run_cell(code,store_history=False)
 assert v.error_before_exec is None and v.error_in_exec is None
 outs=[]
 if cap.stdout:outs.append(nbf.v4.new_output('stream',name='stdout',text=cap.stdout))
 if cap.stderr:outs.append(nbf.v4.new_output('stream',name='stderr',text=cap.stderr))
 for o in cap.outputs:outs.append(nbf.v4.new_output('display_data',data=o.data,metadata=o.metadata))
 nb.cells.append(nbf.v4.new_code_cell(code,execution_count=i,outputs=outs))
nbf.write(nb,D/'experiment.ipynb');O=D/'handoff';O.mkdir(exist_ok=False)
files=['outcome.md','qualify-protocol.md','protocol.md','config.json','registry-check.json','start.utc','qualification-lock.sha256','qualification-lock.utc','source-dependencies.sha256','source.py','qualify.py','qualification.json','qualification.log','assay-dependencies.sha256','cache_order.cc','toolchain.txt','prereg.sha256','prereg.utc','reorder.py','reorder.log','candidate-freeze.sha256','candidate-freeze.utc','candidate-receipt.json','render_config.py','render-config.json','viewer.mjs','viewer.bundle.js','capture.py','capture.log','held-render/receipt.json','evaluate.py','direct-native.json','direct.log','evaluation.log','result.json','pixel_witness.py','pixel-witness.json','pixel-witness.log','pixel_board.py','boards.py','boards-font-first.py','board-font-only.patch','actual-cache-comparison-board.jpg','actual-native-all-poses.jpg','actual-order-pixel-witness.jpg','run-receipt.json','experiment.ipynb','seal.py']
for f in files:
 p=O/f;p.parent.mkdir(exist_ok=True,parents=True);shutil.copy2(D/f,p)
(O/'SHA256SUMS').write_text(''.join(f'{S(p)}  {p.relative_to(O)}\n'for p in sorted(O.rglob('*'))if p.is_file()))
print('manifest',S(O/'SHA256SUMS'),'files',len(files),'reader',S(D/'experiment.ipynb'),'receipt',S(D/'run-receipt.json'),'wall',summary['actualTotalWallSeconds'])
