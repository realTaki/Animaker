from source import *
from solve import lock
from datetime import datetime,timezone
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
import nbformat as nbf,shutil,os
for n in ('qualification-lock.sha256','source-dependencies.sha256','assay-dependencies.sha256','prereg.sha256','candidate-freeze.sha256'):lock(n)
q=J(D/'qualification.json');r=J(D/'result.json');c=J(D/'candidate-receipt.json');d=J(D/'boundary-distortion-diagnostic.json');assert S(SRC)==EXPECT==q['actualSourceSHA256']
assert r['actualCandidateFreezeSHA256']==S(D/'candidate-freeze.sha256')and r['actualPreregSHA256']==S(D/'prereg.sha256')and r['actualSourceQualificationSHA256']==S(D/'qualification.json')and d['actualOriginalResultSHA256']==S(D/'result.json')
assert r['absolute']['passed']==5 and r['comparative']['passed']==2 and not r['strictOverallPass']
for role,v in q['roles'].items():
 p=D/'private-source'/f'{role}.npz';assert S(p)==v['actualPrivateChartInputSHA256']
 with np.load(p)as x:
  assert digest(x['P'])==v['actualPreservedChartOriginalNativePAndIHash'][0]and digest(x['sourceVertexIDs'][x['I']].astype('<i8'))==v['actualPreservedChartOriginalNativePAndIHash'][1]
 for a in 'AB':
  z=c['roles'][role][a];p0=D/'private-candidate-uv'/f'{role}-{a}.npz';ev=D/'private-evaluation'/f'{role}-{a}.npz';assert S(p0)==z['actualPrivateCandidateUVSHA256']and S(ev)==r['roles'][role][a]['actualVisualArraySHA256']and S(D/'candidates'/f'{role}-{a}.glb')==z['actualCandidateStaticGLBSHA256']
  with np.load(p0)as x,np.load(ev)as y:assert np.array_equal(x['uv32'],y['actualReadbackUV'])and digest(y['actualReadbackUV'])==z['actualCandidateUVFloat32SHA256']
end=datetime.now(timezone.utc);start=(D/'start.utc').read_text().strip()
rec={'id':'Q9/e80 genuine untextured native disk UV parameterization','disposition':'Absolute5/5 on all actual Float32 disk mappings, comparative2/3 strict overall reject: B weighted angular conformal log macro23.27% better, posterior normalized absolute area-log mean17.91% worse exceeds10%. Source static P/I/N/C exact, all orientation/overlap constraints pass. Not a whole atlas, texture/art, native rig export or physical geometry claim.','actualSourceSHA256':EXPECT,'actualQualificationLockSHA256':S(D/'qualification-lock.sha256'),'actualQualificationSHA256':S(D/'qualification.json'),'actualPreregSHA256':S(D/'prereg.sha256'),'actualCandidateFreezeSHA256':S(D/'candidate-freeze.sha256'),'actualCandidateReceiptSHA256':S(D/'candidate-receipt.json'),'actualCandidateStaticGLBSHA256':{k:{a:v[a]['actualCandidateStaticGLBSHA256']for a in 'AB'}for k,v in c['roles'].items()},'actualResultSHA256':S(D/'result.json'),'actualBoundaryDistortionDiagnosticSHA256':S(D/'boundary-distortion-diagnostic.json'),'actualBoardsSHA256':{k:S(D/k)for k in ('actual-disk-uv-conformal.jpg','actual-disk-uv-area.jpg')},'actualPrivateTwoSourceChartAndFourCandidateUVAndEvaluationAndStaticGLBHashesVerified':True,'actualSourceOriginalNativeGeometryUnchangedAndChartSourceIdentityPreserved':True,'actualNoPostResultLayoutOrSolverAdjustment':True,'actualSourceQualWallSeconds':q['actualSourceQualificationWallSeconds'],'actualSolveAndExportWallSeconds':{k:{a:v[a]['actualSolveAndExportWallSeconds']for a in 'AB'}for k,v in c['roles'].items()},'actualEvaluationWallSeconds':r['actualEvaluationWallSeconds'],'startUTC':start,'prospectiveLockUTC':(D/'prereg.utc').read_text().strip(),'candidateFreezeUTC':(D/'candidate-freeze.utc').read_text().strip(),'endUTC':end.isoformat(),'actualTotalWallSeconds':(end-datetime.fromisoformat(start.replace('Z','+00:00'))).total_seconds()}
dump(D/'run-receipt.json',rec)
nb=nbf.v4.new_notebook();nb.metadata['kernelspec']={'display_name':'Python 3','language':'python','name':'python3'};nb.cells=[nbf.v4.new_markdown_cell((D/'outcome.md').read_text())]
codes=[
"""from pathlib import Path
import json,hashlib
from IPython.display import display,Image
P=Path('.');J=lambda f:json.loads((P/f).read_text());H=lambda f:hashlib.sha256((P/f).read_bytes()).hexdigest();r=J('result.json');s=J('run-receipt.json')
assert H('result.json')==s['actualResultSHA256']
print(s['disposition']);print(r['absolute']);print(r['comparative'])
for role,z in r['roles'].items():
 print(role)
 for a in 'AB':
  y=z[a];print(a,'conformal',y['actualConformalLogRatioStats'],'area',y['actualAbsLogAreaRatioStats'],'UV overlap',y['actualPositiveOverlapPairsAboveTolerance'],'actual matching AABB',y['actualAABBPositiveExtentPairCount'])""",
"""for n,h in s['actualBoardsSHA256'].items():assert H(n)==h
display(Image(filename='actual-disk-uv-conformal.jpg'))
display(Image(filename='actual-disk-uv-area.jpg'))
print('Source-only original disk boundary region diagnostic:',J('boundary-distortion-diagnostic.json'))""",
"""print('Exact original source and four actual standalone chart outputs:',s['actualSourceSHA256'],s['actualCandidateStaticGLBSHA256'])
print('Actual run receipt:',s)"""]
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
files=['outcome.md','qualify-protocol.md','protocol.md','config.json','gates.json','registry-check.json','start.utc','qualification-lock.sha256','qualification-lock.utc','source-dependencies.sha256','source.py','qualify.py','qualification.json','qualification.log','assay-dependencies.sha256','prereg.sha256','prereg.utc','solve.py','solve.log','candidate-receipt.json','candidate-freeze.sha256','candidate-freeze.utc','evaluate.py','evaluation.log','result.json','diagnostic.py','diagnostic.log','boundary-distortion-diagnostic.json','boards.py','actual-disk-uv-conformal.jpg','actual-disk-uv-area.jpg','seal.py','run-receipt.json','experiment.ipynb']
for f in files:shutil.copy2(D/f,O/f)
(O/'SHA256SUMS').write_text(''.join(f'{S(p)}  {p.relative_to(O)}\n'for p in sorted(O.rglob('*'))if p.is_file()))
print('manifest',S(O/'SHA256SUMS'),'files',len(files),'reader',S(D/'experiment.ipynb'),'receipt',S(D/'run-receipt.json'),'wall',rec['actualTotalWallSeconds'])
