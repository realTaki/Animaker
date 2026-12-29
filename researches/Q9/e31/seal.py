from pathlib import Path
import hashlib,json,shutil,os
from datetime import datetime,timezone
import nbformat as nbf
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
D=Path(__file__).parent;S=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();J=lambda p:json.load(open(D/p));U=lambda p:datetime.fromtimestamp((D/p).stat().st_mtime,timezone.utc).isoformat()
locks=['source-lock.sha256','loop-prereg.sha256']
for n in locks:
 for line in (D/n).read_text().splitlines():
  h,p=line.split(maxsplit=1);assert S(D/p.strip())==h,(n,p)
q=J('qualification.json');r=J('loop-search-result.json');g=J('diagnosis.json')
assert not q['qualificationPass'] and r['actualQualifiedLoops']==0 and r['actualSearchDenominator']==150 and g['actualOriginalQualificationSHA256']==S(D/'qualification.json')and g['actualLoopSearchSHA256']==S(D/'loop-search-result.json')
assert S('${ANIMAKE_PRIOR_PERIODIC_STUDY}/candidate-native.glb')==q['sourceGLBSHA256']==r['actualSourceSHA256']
for v in q['actualTrainingMasks']:assert S(D/'observed'/v['path'])==v['sha256']
assert g['actualBoardSHA256']==S(D/'actual-qualification-board.jpg')
start=(D/'start.utc').read_text().strip();end=datetime.now(timezone.utc)
rec={'id':'Q9/e31 actual boot/toe district source qualification','disposition':'Qualification only STOP; genuine 78-edge centroid district fails projected chart40 reversals/4 proper intersections, actual thick shell authored loop repair0/150. No model construction or held evidence, no A/B conclusion.','actualSourceSHA256':q['sourceGLBSHA256'],'actualSourceQualificationSHA256':S(D/'qualification.json'),'actualLoopSearchPreregSHA256':S(D/'loop-prereg.sha256'),'actualLoopSearchResultSHA256':S(D/'loop-search-result.json'),'actualObservedPrivateProfileSHA256':S(D/'observed/observations.json'),'actualDiagnosisSHA256':S(D/'diagnosis.json'),'actualAssetSHA256':{'actual-qualification-board.jpg':S(D/'actual-qualification-board.jpg')},'actualSourceCodeTree':'4c8752ab6f3bd27ecd5ac9314002e4b22f0e1208','actualLockedSHA256':{k:S(D/k)for k in locks},'actualAuthorVisual':'Personally viewed actual qualification board. Source physical side view shows jagged original interface; front section clearly alternating two layers, four purple projected crossings; actual isolated silhouette inputs complete but jagged at source portal. No candidate or held visual produced.','startUTC':start,'actualFirstQualificationUTC':U('qualification.json'),'actualRepairPreregUTC':(D/'loop-prereg.utc').read_text().strip(),'actualRepairResultUTC':U('loop-search-result.json'),'endUTC':end.isoformat(),'actualWallElapsedSeconds':(end-datetime.fromisoformat(start.replace('Z','+00:00'))).total_seconds(),'actualSourceSafeScope':'Source-only code and actual scalar/visual qualification. Private original raw mesh, exact source boundary coordinates, and eight observed masks not redistributed (hashes retained). No synthetic geometry; no candidate or held.'}
(D/'run-receipt.json').write_text(json.dumps(rec,indent=2)+'\n')
nb=nbf.v4.new_notebook();nb.metadata['kernelspec']={'display_name':'Python 3','language':'python','name':'python3'};nb.cells=[nbf.v4.new_markdown_cell((D/'outcome.md').read_text())]
codes=["import json,hashlib\nfrom pathlib import Path\nfrom IPython.display import display,Image\nP=Path('.');r=json.load(open(P/'run-receipt.json'));q=json.load(open(P/'qualification.json'));e=json.load(open(P/'loop-search-result.json'));g=json.load(open(P/'diagnosis.json'))\nassert hashlib.sha256((P/'qualification.json').read_bytes()).hexdigest()==r['actualSourceQualificationSHA256']\nprint(r['disposition']);print('Actual genuine source qualification:',q);print('Actual selected outer/inner/closing T:',g['actualSelectedOuterInnerClosingT'])",
"assert hashlib.sha256((P/'loop-search-result.json').read_bytes()).hexdigest()==r['actualLoopSearchResultSHA256']\nprint('Actual native authored-loop qualification:',{k:v for k,v in e.items()if k!='actualRows'});print('Actual family counts',[(f,sum(x['id'].startswith(f)for x in e['actualRows']))for f in ['layer0','layer1','meridian']]);print('Actual first/last checked loops',e['actualRows'][0],e['actualRows'][-1])",
"p=P/'actual-qualification-board.jpg';assert hashlib.sha256(p.read_bytes()).hexdigest()==r['actualAssetSHA256'][p.name];display(Image(filename=str(p)));print(r['actualAuthorVisual']);print('Actual qualification-only elapsed wall',r['actualWallElapsedSeconds'])"]
sh=InteractiveShell.instance();os.chdir(D)
for i,code in enumerate(codes,1):
 with capture_output(stdout=True,stderr=True,display=True)as c:z=sh.run_cell(code,store_history=False)
 assert z.error_before_exec is None and z.error_in_exec is None,(i,z.error_before_exec,z.error_in_exec)
 out=[]
 if c.stdout:out.append(nbf.v4.new_output('stream',name='stdout',text=c.stdout))
 if c.stderr:out.append(nbf.v4.new_output('stream',name='stderr',text=c.stderr))
 for o in c.outputs:out.append(nbf.v4.new_output('display_data',data=o.data,metadata=o.metadata))
 nb.cells.append(nbf.v4.new_code_cell(code,execution_count=i,outputs=out))
nbf.write(nb,D/'experiment.ipynb');H=D/'handoff';assert not H.exists();H.mkdir()
files=['outcome.md','qualification.json','loop-search-protocol.md','loop-search-result.json','diagnosis.json','run-receipt.json','experiment.ipynb','actual-qualification-board.jpg','start.utc','loop-prereg.utc','qualification.log','loop-search.log',*locks]+[p.name for p in D.glob('*.py')]
for n in sorted(set(files)):shutil.copy2(D/n,H/n)
(H/'SHA256SUMS').write_text(''.join(f'{S(p)}  {p.relative_to(H)}\n'for p in sorted(H.rglob('*'))if p.is_file()))
print('manifest',S(H/'SHA256SUMS'),'files',len((H/'SHA256SUMS').read_text().splitlines()),'reader',S(D/'experiment.ipynb'),'receipt',S(D/'run-receipt.json'),'wall',rec['actualWallElapsedSeconds'])
