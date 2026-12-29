from pathlib import Path
import json,shutil,os,hashlib
from datetime import datetime,timezone
import nbformat as nbf
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
from source import D,SRC,SH,S
J=lambda p:json.load(open(D/p));U=lambda p:datetime.fromtimestamp((D/p).stat().st_mtime,timezone.utc).isoformat()
for f in ['prereg.sha256','candidate-freeze.sha256']:
 for line in (D/f).read_text().splitlines():
    h,p=line.split(maxsplit=1);assert S(D/p)==h
r=J('result.json');g=J('geometry-result.json');c=J('candidate-receipt.json');b=J('held-render/receipt.json');w=J('departure-witness.json')
assert r['passed']==4 and r['total']==7 and not r['strictPass']
for k,p in [('preregSHA256','prereg.sha256'),('qualificationSHA256','qualification.json'),('candidateReceiptSHA256','candidate-receipt.json'),('geometryResultSHA256','geometry-result.json'),('ordinaryCaptureReceiptSHA256','held-render/receipt.json')]:assert r[k]==S(D/p)
assert S(SRC)==SH==b['inputSHA256']['Original']
for a,v in c['arms'].items():assert S(D/'candidates'/f'{a}.glb')==v['actualCandidateSHA256']==b['inputSHA256'][a]
for n,h in g['privateWitnessSHA256'].items():assert S(D/'private-geometry'/n)==h
assert len(b['actualFrameNPZSHA256'])==18
for n,h in b['actualFrameNPZSHA256'].items():assert S(D/'held-render'/f'{n}.npz')==h
world={z['id']:z['actualNativeWorldFloat32SHA256']for z in b['records']if z['arm']=='Original'};assert len(world)==6 and len(set(world.values()))==5 and world['Original-stride-a']==world['Original-stride-b']
assets=['actual-native-diagonals-compact.jpg','actual-native-diagonals-all.jpg','actual-native-diagonal-metrics.png','actual-native-diagonal-roster.png','actual-native-diagonal-departure.png']
start=(D/'start.utc').read_text().strip();end=datetime.now(timezone.utc)
receipt={'id':'Q9/e40 actual native paired mantle-grid diagonal choice','disposition':'4/7 strict reject. A-rest and B pose-aware tiny actual B hinge P95 gain vs A, new fixed context contact IDs, actual paired triangulated surface departure 12.337mm despite exact all native vertices and visual near identity. Source inherited topology/physical gap defects separate, 6 observations/5 distinct poses. No default.','actualSourceSHA256':SH,'actualCandidateSHA256':{a:v['actualCandidateSHA256']for a,v in c['arms'].items()},'preregSHA256':S(D/'prereg.sha256'),'candidateFreezeSHA256':S(D/'candidate-freeze.sha256'),'qualificationSHA256':S(D/'qualification.json'),'resultSHA256':S(D/'result.json'),'actualGeometryReceiptSHA256':S(D/'geometry-result.json'),'actualNativeCaptureReceiptSHA256':S(D/'held-render/receipt.json'),'actualHighestDepartureWitnessSHA256':S(D/'departure-witness.json'),'actualAssetsSHA256':{n:S(D/n)for n in assets},'actualHeldOriginalNativeWorldDigests':world,'actualDistinctHeldGeometries':5,'actualHeldCaseObservations':6,'actualOriginalNativeSourceStrictPhysicalCounts':{'selfPairs':sum(s['actualSourceSelfTrianglePairCount']for h in g['heldRows']for s in h['shells'].values()),'fixedContextPairs':sum(s['actualSourceContextTrianglePairCount']for h in g['heldRows']for s in h['shells'].values()),'negativeFacingCellWallOccurrences':sum(s['actualSourceNonpositiveGapFacingCellWallCount']for h in g['heldRows']for s in h['shells'].values()),'negativeFacingTriangleOccurrences':sum(s['sourceOriginal']['nativeNegativeGapFacingFaces']for h in g['heldRows']for s in h['shells'].values())},'actualArmNegativeFacingCounts':{a:{'cellWallOccurrences':sum(s['arms'][a]['actualNonpositiveGapFacingCellWallCount']for h in g['heldRows']for s in h['shells'].values()),'triangleOccurrences':sum(s['arms'][a]['outline']['nativeNegativeGapFacingFaces']for h in g['heldRows']for s in h['shells'].values())}for a in ('A','B')},'actualIndependentBundleRebuildExact':S(D/'viewer.bundle.js')==S('${ANIMAKE_Q9_E40_REBUILT_BUNDLE}'),'actualBundleSHA256':S(D/'viewer.bundle.js'),'startUTC':start,'actualQualificationUTC':U('qualification.json'),'preregUTC':(D/'prereg.utc').read_text().strip(),'actualCandidateFreezeUTC':U('candidate-freeze.sha256'),'actualGeometryUTC':U('geometry-result.json'),'actualNativeCaptureUTC':U('held-render/receipt.json'),'actualFirstScoreUTC':U('result.json'),'actualDepartureWitnessUTC':U('departure-witness.json'),'endUTC':end.isoformat(),'actualWallElapsedSeconds':(end-datetime.fromisoformat(start.replace('Z','+00:00'))).total_seconds(),'actualToolSeconds':{'selectionAndIWrite':{a:v['actualBuildSeconds']for a,v in c['arms'].items()},'geometryAndStrictContacts':sum(x['actualGeometrySeconds']for x in g['heldRows']),'actualNativeCapture':b['wallSeconds']},'actualAuthorVisualScope':'Personally inspected actual native compact source/A/B ordinary comparison and highest departure actual 3D native cell diagnostic. Source/A/B ordinary visual difference near invisible, exact geometry witness demonstrates local geometric surface change despite same vertex arrays, no production/art claim.'}
assert receipt['actualIndependentBundleRebuildExact']
(D/'run-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
nb=nbf.v4.new_notebook();nb.metadata['kernelspec']={'display_name':'Python 3','language':'python','name':'python3'};nb.cells=[nbf.v4.new_markdown_cell((D/'outcome.md').read_text())]
codes=["import json,hashlib\nfrom pathlib import Path\nfrom IPython.display import Image,display\nP=Path('.');r=json.load(open(P/'run-receipt.json'));e=json.load(open(P/'result.json'));g=json.load(open(P/'geometry-result.json'));q=json.load(open(P/'qualification.json'));c=json.load(open(P/'candidate-receipt.json'));w=json.load(open(P/'departure-witness.json'))\nassert hashlib.sha256((P/'result.json').read_bytes()).hexdigest()==r['resultSHA256']\ndef show(n):\n assert hashlib.sha256((P/n).read_bytes()).hexdigest()==r['actualAssetsSHA256'][n];display(Image(filename=str(P/n)))\nprint(r['disposition']);print('Actual source qualification',q);print('Actual candidate SHA',r['actualCandidateSHA256']);print('Source-relative original physical counts',r['actualOriginalNativeSourceStrictPhysicalCounts']);print('Original and candidate negative facing',r['actualArmNegativeFacingCounts']);print(e['gates'])",
"print('Actual A/B rest and pose-aware alternate/abstain',[(a,[(n,v['actualSelectedAlternateCells'],v['actualNeitherAdmissibleCells'])for n,v in s['shells'].items()])for a,s in c['arms'].items()]);print('Held metrics',e['heldGeometry']);print('Actual raw/native readback',g['actualExactRawNativeReadback']);show('actual-native-diagonal-roster.png');show('actual-native-diagonal-metrics.png')",
"print('Actual 6 case observations / 5 distinct native geometry hashes',r['actualHeldOriginalNativeWorldDigests']);print('Actual maximum source surface departure witness',w);show('actual-native-diagonal-departure.png')",
"print('Actual native consumer image results',e['actualImageCases']);show('actual-native-diagonals-compact.jpg');print('Actual timing',r['actualWallElapsedSeconds'],r['actualToolSeconds']);show('actual-native-diagonals-all.jpg')"]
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
files=['outcome.md','protocol.md','registry-check.json','qualification.json','candidate-receipt.json','candidate-freeze.sha256','geometry-result.json','held-render/receipt.json','result.json','run-receipt.json','departure-witness.json','config.json','render-config.json','prereg.sha256','prereg.utc','dependency-pins.sha256','start.utc','qualification.log','build.log','geometry.log','capture.log','evaluation.log','viewer.mjs','viewer.bundle.js','bundle-rebuild.log','experiment.ipynb',*assets]+[p.name for p in D.glob('*.py')]
for n in sorted(set(files)):
 (H/n).parent.mkdir(exist_ok=True,parents=True);shutil.copy2(D/n,H/n)
(H/'SHA256SUMS').write_text(''.join(f'{S(p)}  {p.relative_to(H)}\n'for p in sorted(H.rglob('*'))if p.is_file()))
print('manifest',S(H/'SHA256SUMS'),'files',len((H/'SHA256SUMS').read_text().splitlines()),'reader',S(D/'experiment.ipynb'),'receipt',S(D/'run-receipt.json'),'wall',receipt['actualWallElapsedSeconds'])
