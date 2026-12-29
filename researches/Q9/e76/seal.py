"""Seal source-safe exact evidence; only verify existing frozen files, no pose, fit or render."""
from source import *
from build import lock
from datetime import datetime,timezone
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
import nbformat as nbf,shutil,os
for n in ('qualification-lock.sha256','untextured-scope-lock.sha256','prereg.sha256','selection-freeze.sha256','candidate-freeze.sha256','source-dependencies.sha256','assay-dependencies.sha256'):lock(n)
q=J(D/'qualification.json');u=J(D/'qualification-untextured.json');r=J(D/'result.json');n=J(D/'native-evaluation.json');c=J(D/'candidate-receipt.json');v=J(D/'held-render/receipt.json');w=J(D/'contact-witness.json')
assert S(SRC)==EXPECT and not q['qualified'] and u['qualified'] and u['actualFirstQualificationSHA256']==S(D/'qualification.json')and S(D/'private-source-geometry.npz')==q['actualPrivateSourceGeometrySHA256']
assert r['actualNativeEvaluationSHA256']==S(D/'native-evaluation.json')and r['actualStockCaptureSHA256']==S(D/'held-render/receipt.json')and r['actualCandidateFreezeSHA256']==S(D/'candidate-freeze.sha256')and w['actualNativeEvaluationSHA256']==S(D/'native-evaluation.json')
assert all(r['absolute'][a]['passed']==4 and not r['absolute'][a]['strictAbsolutePass']for a in 'AB')and r['comparative']['passed']==2 and not r['actualOverallStrictBPass']
assert w['actualBoardSHA256']==S(D/'actual-neck-contact-witness-first.jpg')and S(D/'private-evaluation/native-default-contacts.json')==w['actualSourceContactFileSHA256']
for rr in q['actualOriginalDevShapeDataRows']:
 k=rr['actualState']['id'];f=D/'private-development'/f'{k}.npy';assert S(f)==rr['actualPrivateWorldSHA256']and digest(np.load(f))==rr['actualNativeOriginalWorldSHA256']and S(D/'private-development'/f'{k}-proper.json')==rr['actualPrivateOriginalContactIDsSHA256']
for a in 'AB':
 assert S(D/'candidates'/f'{a}.glb')==c['roles'][a]['actualCandidateGLBSHA256']
 O=D/'private-lineage';z=J(D/'reduction-receipt.json')['roles'][a];assert S(O/f'{a}.json')==z['actualPrivateOriginalLineageSHA256'] and S(O/f'{a}.npz')==z['actualPrivateNativeMapSHA256']
p=D/'private-evaluation';nc=nv=nd=0
for x in n['rows']:
 k=x['id'];assert S(p/f'{k}-contacts.json')==x['actualPrivateOriginalCandidateContactsSHA256'];nc+=1
 assert S(p/f'{k}-visual.npz')==x['actualPrivateVisualSHA256'];nv+=1
 for a,z in x['actualDirectWorldRows'].items():
  f=p/f'{k}-{a}-full.npy';assert S(f)==z['privateSHA256'] and digest(np.load(f))==z['sha256'];nd+=1
assert (nc,nv,nd)==(10,10,30)
records={x['id']:x for x in v['records']};assert len(records)==30 and set(records)==set(v['actualFrameNPZSHA256'])
for k,z in records.items():
 f=D/'held-render'/f'{k}.npz';assert S(f)==v['actualFrameNPZSHA256'][k]
 with np.load(f)as a:assert H(a['world'].astype('<f4').tobytes())==z['actualGBufferHashes']['world']and H(a['color'][::-1].copy().tobytes())==z['actualGBufferHashes']['color']
end=datetime.now(timezone.utc);start=(D/'start.utc').read_text().strip()
rec={'id':'Q9/e76 genuine untextured native head expression-aware LOD','disposition':'Both absolute 4/5 and B comparative2/4 reject. True matched18,000 triangles and sampled excellent original shape/masks. Mean local active gain21.19%, absolute .00413mm below locked .05; both20 unsupported proper contacts, B more unresolved ambiguity. Actual native survivor/other exact; no production acceptance.','actualSourceSHA256':EXPECT,'actualOriginalSourceFirstQualificationSHA256':S(D/'qualification.json'),'actualRootApprovedUntexturedScopeLockSHA256':S(D/'untextured-scope-lock.sha256'),'actualUntexturedQualificationSHA256':S(D/'qualification-untextured.json'),'actualPreregSHA256':S(D/'prereg.sha256'),'actualSelectionFreezeSHA256':S(D/'selection-freeze.sha256'),'actualCandidateFreezeSHA256':S(D/'candidate-freeze.sha256'),'actualCandidateSHA256':{a:c['roles'][a]['actualCandidateGLBSHA256']for a in 'AB'},'actualNativeEvaluationSHA256':S(D/'native-evaluation.json'),'actualNativeOrdinaryReceiptSHA256':S(D/'held-render/receipt.json'),'actualFinalResultSHA256':S(D/'result.json'),'actualExistingStoredContactWitnessSHA256':S(D/'contact-witness.json'),'actualFirstContactBoardSHA256':S(D/'actual-neck-contact-witness-first.jpg'),'actualPresentationOnlyLayoutCodeSHA256':S(D/'contact_board_layout.py'),'actualPresentationOnlyLayoutNote':'Initial actual contact witness board title clipped and label approached facet; revised title and vertical label placement only, reading same frozen existing world and witness coordinates, no new contact/pose or result changes. First exact image/receipt preserved.','actualBoardSHA256':{f:S(D/f)for f in ('actual-expression-lod-board.jpg','actual-expression-all-stock.jpg','actual-neck-contact-witness.jpg')},'actualVerifiedOriginalSourceAndCandidatesAndSelectionAndSourceDevHashes':True,'actualVerifiedPrivateContactAndVisualAndCompleteDirectReadbackHashes':[nc,nv,nd],'actualAll30PrivateStockWorldRGBAHashesVerified':True,'actualReductionWallSeconds':r['actualSourceRespectingSelectionWallSeconds'],'actualExportWallSeconds':{a:c['roles'][a]['actualExportWallSeconds']for a in 'AB'},'actualNativeEvaluationWallSeconds':r['actualNativeEvaluationWallSeconds'],'actualFullStockCaptureWallSeconds':v['wallSeconds'],'actualNoRetuneOrNewPoseForWitness':True,'startUTC':start,'originalQualificationLockUTC':(D/'qualification-lock.utc').read_text().strip(),'untexturedClarificationLockUTC':(D/'untextured-scope-lock.utc').read_text().strip(),'prospectiveLockUTC':(D/'prereg.utc').read_text().strip(),'candidateFreezeUTC':(D/'candidate-freeze.utc').read_text().strip(),'sourceFinalResultUTC':datetime.fromtimestamp((D/'result.json').stat().st_mtime,timezone.utc).isoformat(),'endUTC':end.isoformat(),'actualTotalWallSeconds':(end-datetime.fromisoformat(start.replace('Z','+00:00'))).total_seconds()}
dump(D/'run-receipt.json',rec)
nb=nbf.v4.new_notebook();nb.metadata['kernelspec']={'display_name':'Python 3','language':'python','name':'python3'};nb.cells=[nbf.v4.new_markdown_cell((D/'outcome.md').read_text())]
codes=[
"""from pathlib import Path
import json,hashlib
from IPython.display import Image,display
P=Path('.');J=lambda f:json.loads((P/f).read_text());H=lambda f:hashlib.sha256((P/f).read_bytes()).hexdigest()
r=J('result.json');s=J('run-receipt.json');w=J('contact-witness.json')
assert H('result.json')==s['actualFinalResultSHA256']
print(s['disposition'])
q=J('qualification.json');u=J('qualification-untextured.json');print('Original qualification:',q['qualificationGates']);print('Untextured source-only requalification:',u['actualRequalifiedGates'])
print('Actual native results:',r['arms'])
print('Absolute:',r['absolute']);print('Comparative:',r['comparative'])""",
"""for k,h in s['actualBoardSHA256'].items():assert H(k)==h
display(Image(filename='actual-expression-lod-board.jpg'))
display(Image(filename='actual-neck-contact-witness.jpg'))
print('Actual fixed native new-contact witness, source original no intersection:',w['newUnsupportedPairs'])""",
"""display(Image(filename='actual-expression-all-stock.jpg'))
print('Exact native source and two frozen candidate files:',s['actualSourceSHA256'],s['actualCandidateSHA256'])
print('Actual run time seconds:',s['actualTotalWallSeconds'],s['actualReductionWallSeconds'],s['actualExportWallSeconds'],s['actualNativeEvaluationWallSeconds'],s['actualFullStockCaptureWallSeconds'])"""]
sh=InteractiveShell.instance();os.chdir(D)
for i,code in enumerate(codes,1):
 with capture_output(stdout=True,stderr=True,display=True)as cap:z=sh.run_cell(code,store_history=False)
 assert z.error_before_exec is None and z.error_in_exec is None
 outs=[]
 if cap.stdout:outs.append(nbf.v4.new_output('stream',name='stdout',text=cap.stdout))
 if cap.stderr:outs.append(nbf.v4.new_output('stream',name='stderr',text=cap.stderr))
 for o in cap.outputs:outs.append(nbf.v4.new_output('display_data',data=o.data,metadata=o.metadata))
 nb.cells.append(nbf.v4.new_code_cell(code,execution_count=i,outputs=outs))
nbf.write(nb,D/'experiment.ipynb');O=D/'handoff';O.mkdir(exist_ok=False)
files=['outcome.md','qualify-protocol.md','protocol.md','config.json','gates.json','registry-check.json','start.utc','qualification-lock.sha256','qualification-lock.utc','source-dependencies.sha256','source.py','qualify.py','qualification.json','qualification.log','untextured-scope.md','untextured-scope-lock.sha256','untextured-scope-lock.utc','requalify.py','requalify.log','qualification-untextured.json','assay-dependencies.sha256','prereg.sha256','prereg.utc','build.py','build.log','selection-freeze.sha256','reduction-receipt.json','candidate-receipt.json','candidate-freeze.sha256','candidate-freeze.utc','evaluate.py','evaluation.log','native-evaluation.json','render-config.json','viewer.mjs','viewer.bundle.js','capture.py','capture.log','held-render/receipt.json','finalize.py','finalize.log','result.json','contact_witness.py','contact-witness.json','actual-neck-contact-witness-first.jpg','contact_board_layout.py','actual-neck-contact-witness.jpg','boards.py','actual-expression-lod-board.jpg','actual-expression-all-stock.jpg','run-receipt.json','experiment.ipynb','seal.py']
for f in files:
 p=O/f;p.parent.mkdir(exist_ok=True,parents=True);shutil.copy2(D/f,p)
(O/'SHA256SUMS').write_text(''.join(f'{S(f)}  {f.relative_to(O)}\n'for f in sorted(O.rglob('*'))if f.is_file()))
print('manifest',S(O/'SHA256SUMS'),'files',len(files),'reader',S(D/'experiment.ipynb'),'receipt',S(D/'run-receipt.json'),'wall',rec['actualTotalWallSeconds'])
