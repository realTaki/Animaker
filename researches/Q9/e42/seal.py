from pathlib import Path
import json,shutil,os,hashlib
from datetime import datetime,timezone
import nbformat as nbf
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
from owner_source import D,SRC,SH,S
J=lambda p:json.load(open(D/p));U=lambda p:datetime.fromtimestamp((D/p).stat().st_mtime,timezone.utc).isoformat()
for f in ['prereg.sha256','candidate-freeze.sha256']:
 for line in (D/f).read_text().splitlines():
    h,p=line.split(maxsplit=1);assert S(D/p)==h
r=J('result.json');g=J('geometry-result.json');c=J('candidate-receipt.json');b=J('held-render/receipt.json');co=J('contact-owner-diagnostic.json');w=J('gap-witness.json');ar=J('assignment-receipt.json')
assert r['passed']==4 and r['total']==6 and not r['strictPass']
for k,p in [('actualPreregSHA256','prereg.sha256'),('actualQualificationSHA256','qualification.json'),('actualCandidateReceiptSHA256','candidate-receipt.json'),('actualGeometryResultSHA256','geometry-result.json'),('actualNativeConsumerReceiptSHA256','held-render/receipt.json')]:assert r[k]==S(D/p)
assert S(SRC)==SH==b['inputSHA256']['A'] and S(D/'candidate.glb')==c['actualCandidateSHA256']==b['inputSHA256']['B']
assert ar['actualPrivateSourceInputSHA256']==S(D/'private-owner-input.json') and co['actualGeometryResultSHA256']==S(D/'geometry-result.json')
for n,v in ar['shells'].items():
 stem='left'if n.endswith('l/0')else'right';assert S(D/'private-native-assignment'/f'{stem}-J.bin')==v['actualJointArraySHA256']and S(D/'private-native-assignment'/f'{stem}-W.bin')==v['actualWeightArraySHA256']
for n,s in g['actualPrivateWitnessSHA256'].items():assert S(D/'private-geometry'/n)==s
assert len(b['actualFrameNPZSHA256'])==16
for n,s in b['actualFrameNPZSHA256'].items():assert S(D/'held-render'/f'{n}.npz')==s
assets=['actual-paired-owner-compact.jpg','actual-paired-owner-all.jpg','actual-paired-owner-gap.png','actual-paired-owner-contacts.png','actual-paired-owner-gap-witness.png']
start=(D/'start.utc').read_text().strip();end=datetime.now(timezone.utc)
rec={'id':'Q9/e42 actual paired-wall exterior owner native skin weights','disposition':'4/6 strict reject. Strong actual held nominal source thickness improvement and protected exterior exact, actual newly negative original faces and newly crossing self/outside/between native face IDs. Actual stock visible near identity. No universal rule or default.','actualSourceSHA256':SH,'actualCandidateSHA256':c['actualCandidateSHA256'],'actualPreregSHA256':S(D/'prereg.sha256'),'actualCandidateFreezeSHA256':S(D/'candidate-freeze.sha256'),'actualQualificationSHA256':S(D/'qualification.json'),'actualResultSHA256':S(D/'result.json'),'actualGeometryReceiptSHA256':S(D/'geometry-result.json'),'actualAssignmentReceiptSHA256':S(D/'assignment-receipt.json'),'actualNativeCaptureReceiptSHA256':S(D/'held-render/receipt.json'),'actualExistingContactOwnerDiagnosticSHA256':S(D/'contact-owner-diagnostic.json'),'actualLargestGapWitnessSHA256':S(D/'gap-witness.json'),'actualAssetsSHA256':{n:S(D/n)for n in assets},'actualDistinctNativeHeldGeometries':r['actualDistinctSourceNativeHeldGeometries'],'actualDistinctAllStateGeometries':r['actualDistinctSourceAllStateGeometries'],'actualIndependentBundleRebuildExact':S(D/'viewer.bundle.js')==S('${ANIMAKE_Q9_E42_REBUILT_BUNDLE}'),'actualBundleSHA256':S(D/'viewer.bundle.js'),'startUTC':start,'actualQualificationUTC':U('qualification.json'),'actualPreregUTC':(D/'prereg.utc').read_text().strip(),'actualCandidateFreezeUTC':U('candidate-freeze.sha256'),'actualGeometryUTC':U('geometry-result.json'),'actualCaptureUTC':U('held-render/receipt.json'),'actualFirstEvaluationUTC':U('result.json'),'actualLargestGapDiagnosticUTC':U('gap-witness.json'),'endUTC':end.isoformat(),'actualWallElapsedSeconds':(end-datetime.fromisoformat(start.replace('Z','+00:00'))).total_seconds(),'actualToolSeconds':{'actualOwnerAssignmentAndNativeWrite':c['actualBuildSeconds'],'actualPhysicalGeometryAndContacts':sum(x['actualGeometrySeconds']for x in g['actualRows']),'actualOrdinaryNativeCapture':b['wallSeconds']},'actualAuthorVisualScope':'Actual stock color and native normal comparison board, gap curves, and largest existing native pair gap 3D witness personally inspected. External source/B appearance near identical, large actual inner body gap displacement and new contacts not evident. No art acceptance or production default.'}
assert rec['actualIndependentBundleRebuildExact'] and rec['actualDistinctNativeHeldGeometries']==7 and rec['actualDistinctAllStateGeometries']==8
(D/'run-receipt.json').write_text(json.dumps(rec,indent=2)+'\n')
nb=nbf.v4.new_notebook();nb.metadata['kernelspec']={'display_name':'Python 3','language':'python','name':'python3'};nb.cells=[nbf.v4.new_markdown_cell((D/'outcome.md').read_text())]
codes=["import json,hashlib\nfrom pathlib import Path\nfrom IPython.display import Image,display\nP=Path('.');r=json.load(open(P/'run-receipt.json'));e=json.load(open(P/'result.json'));g=json.load(open(P/'geometry-result.json'));q=json.load(open(P/'qualification.json'));c=json.load(open(P/'candidate-receipt.json'));w=json.load(open(P/'gap-witness.json'));co=json.load(open(P/'contact-owner-diagnostic.json'))\nassert hashlib.sha256((P/'result.json').read_bytes()).hexdigest()==r['actualResultSHA256']\ndef show(n):\n assert hashlib.sha256((P/n).read_bytes()).hexdigest()==r['actualAssetsSHA256'][n];display(Image(filename=str(P/n)))\nprint(r['disposition']);print('Actual source and candidate native SHA',r['actualSourceSHA256'],r['actualCandidateSHA256']);print('Actual source legal explicit owner qualification',q);print('Exact raw actual canonical owner assignment',c['shells']);print('Actual raw independent source readback',g['actualRawNativeReadback']);print('Fixed gates',e['gates'])",
"print('Actual native seven held nominal gap measurements',e['actualHeldGap']);print('Original/B all-state signed facing, degeneracy and exact triangle contacts',e['actualPhysicalAllStates'],e['actualBetweenShells']);print('Actual new fixed-context owners',co['actualNovelOriginalContextOwnerCounts']);show('actual-paired-owner-gap.png');show('actual-paired-owner-contacts.png')",
"print('Actual largest source original gap witness',w);show('actual-paired-owner-gap-witness.png');print('Actual stock native consumer visible owner and normal metrics',e['actualImageCases']);show('actual-paired-owner-compact.jpg')",
"print('Actual receipts/times',r);show('actual-paired-owner-all.jpg')"]
sh=InteractiveShell.instance();os.chdir(D)
for i,code in enumerate(codes,1):
 with capture_output(stdout=True,stderr=True,display=True)as cap:z=sh.run_cell(code,store_history=False)
 assert z.error_before_exec is None and z.error_in_exec is None,(i,z.error_before_exec,z.error_in_exec)
 outs=[]
 if cap.stdout:outs.append(nbf.v4.new_output('stream',name='stdout',text=cap.stdout))
 if cap.stderr:outs.append(nbf.v4.new_output('stream',name='stderr',text=cap.stderr))
 for o in cap.outputs:outs.append(nbf.v4.new_output('display_data',data=o.data,metadata=o.metadata))
 nb.cells.append(nbf.v4.new_code_cell(code,execution_count=i,outputs=outs))
nbf.write(nb,D/'experiment.ipynb');H=D/'handoff';assert not H.exists();H.mkdir()
files=['outcome.md','protocol.md','registry-check.json','qualification.json','qualification-python.json','qualification-owner.json','qualification.log','qualification-owner.log','assignment-receipt.json','candidate-receipt.json','candidate-freeze.sha256','geometry-result.json','held-render/receipt.json','contact-owner-diagnostic.json','gap-witness.json','result.json','run-receipt.json','config.json','render-config.json','prereg.sha256','prereg.utc','dependency-pins.sha256','start.utc','build.log','geometry.log','capture.log','evaluation.log','viewer.mjs','viewer.bundle.js','qualify-owner.mjs','assign-owner.mjs','bundle-rebuild.log','experiment.ipynb',*assets]+[p.name for p in D.glob('*.py')]
for n in sorted(set(files)):
 (H/n).parent.mkdir(exist_ok=True,parents=True);shutil.copy2(D/n,H/n)
(H/'SHA256SUMS').write_text(''.join(f'{S(p)}  {p.relative_to(H)}\n'for p in sorted(H.rglob('*'))if p.is_file()))
print('manifest',S(H/'SHA256SUMS'),'files',len((H/'SHA256SUMS').read_text().splitlines()),'reader',S(D/'experiment.ipynb'),'receipt',S(D/'run-receipt.json'),'wall',rec['actualWallElapsedSeconds'])
