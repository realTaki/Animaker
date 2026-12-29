"""Execute the single evidence reader from immutable actual source receipts and generated pictures (no fitting/rendering)."""
from pathlib import Path
import json,os
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
D=Path(__file__).resolve().parent;os.chdir(D);cells=[]
def md(s):cells.append({'cell_type':'markdown','metadata':{},'source':s.splitlines(True)})
def code(s):cells.append({'cell_type':'code','metadata':{},'source':s.splitlines(True),'execution_count':None,'outputs':[]})
md("# Q9/e101 · Native nail-tip terminal curvature\nTwo qualified genuine CC0 author geometry controls, one source abstention, all four converged but both arms rejected. Actual source-assisted visible shape observations, local geometry only, not separate nail mesh. Single executed read-only reader.")
code("""from pathlib import Path
import json,hashlib
S=Path('fit62/scouts/nail-native')
def load(n):return json.loads((S/n).read_text())
def sha(n):return hashlib.sha256((S/n).read_bytes()).hexdigest()
o=load('observations/acquisition.json');f=load('frozen/freeze.json');r=load('evaluated/result.json')
assert sha('evaluated/result.json')=='f2aa755195e18570de1452ac3c65eedbf142711855534afc822e1334deb47d8c'
assert sha('frozen/freeze.json')==r['actualCandidateFreezeSHA']
for k,v in o['actualTargets'].items(): print(k,'eligible',v['actualObservationQualifies'],'observed RMS',v['actualRMSDeltaMM'],'scalar count',v['actualScalarsAtLeast0_2MM'])
print('Actual neutral source domain:',{k:v for k,v in load('tip-neutral-qualification.json').items() if k in ['actualLocalV','actualCoreV','actualLocalIncidentT','actualCoreIncidentT','actualObservedT','actualLocalWeightRange']})
print('Shared dorsal gate from source-only visible top row changes, frozen before fit.')
""")
md("## Actual geometry and held observations\nBoth arms use same source-informed dorsal support; A has3 controls and B adds1 lateral curvature. Independent original author source evaluation after all four candidates froze. Both actual solver convergence and failed gates retained.")
code("""for k,z in r['actualResults'].items():
 print(k,'A/B solver:',[(a,q['solverCalls'],q['solverSuccess'],q['observationOnlyJacobianRank'],q['params'])for a,q in f['arms'][k].items()])
 print('Actual author active native rows/within selected dorsal:',z['sourceOriginalAuthorAllActiveRows'],z['sourceOriginalAuthorAllActiveRows']-z['sourceOutsideDorsalActiveRows'])
 for a in ['N','A','B']:
  d=z['doseGeometryAndPhysical']['1.0'][a]
  print(a,'core/local XYZ RMS mm',d['coreActiveXYZ']['RMSMM'],d['localActiveXYZ']['RMSMM'],'actual train',z['actualTrain'][a]['MAEMM'],'held',z['actualHeldAggregate'][a])
 print('Strict and relative gates',z['absolutePassed'],z['comparativePassed'],z['absoluteGates'],z['comparativeGates'])
""")
code("""for k,z in r['actualResults'].items():
 for t,v in z['doseGeometryAndPhysical'].items():
  print(k,t,[(a,v[a]['sourceRelativePhysical'],v[a]['boundary'])for a in ['T','A','B']])
print('Shared B recommendation?',r['sharedBRecommendation'])
""")
md("## Actual native source and frozen candidate comparison\nLongAlmond B better in pointed top outline, but held actual profile and 3D depth remain inaccurate. Actual source nail is thin and near-horizontal; source sampled side rows miss its top shape. No post-held modification.")
code("""from IPython.display import display, Image
for k,z in r['actualResults'].items():
 p=f'evaluated/{k}/actual-tip-board.jpg'
 assert sha(p)==z['actualBoardSHA']
 display(Image(filename=str(S/p)))
""")
code("""p=json.loads(Path('provenance-and-resources.json').read_text())
print({k:p[k]for k in ('host','sourceReuse','actualSourceAcquisitionS','actualFitS','actualHeldEvalS','peakRSSKiB','observedStudyDiskPreSealMiB')})
print('Final: retain negative and abstention; do not adopt extra curvature based solely on observed silhouette.')
""")
sh=InteractiveShell.instance();ns={};n=0
for c in cells:
 if c['cell_type']!='code':continue
 n+=1;c['execution_count']=n
 with capture_output(display=True)as cap:exec(''.join(c['source']),ns)
 if cap.stdout:c['outputs'].append({'output_type':'stream','name':'stdout','text':cap.stdout.splitlines(True)})
 if cap.stderr:c['outputs'].append({'output_type':'stream','name':'stderr','text':cap.stderr.splitlines(True)})
 for z in cap.outputs:c['outputs'].append({'output_type':'display_data','data':z.data,'metadata':z.metadata})
assert sum('image/jpeg'in o.get('data',{})for c in cells for o in c.get('outputs',[]))==2
r={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.12'}},'nbformat':4,'nbformat_minor':5}
(D/'experiment.ipynb').write_text(json.dumps(r,indent=1)+'\n');print('executed',n,'reader cells, two actual JPEG')
