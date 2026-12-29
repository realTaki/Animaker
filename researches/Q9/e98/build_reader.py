"""Build one executed read-only Notebook from existing immutable receipts/images; no fit, source renderer or candidate call."""
from pathlib import Path
import json,hashlib,base64,contextlib,io,os
D=Path(__file__).resolve().parent
cells=[]
def md(s):cells.append({'cell_type':'markdown','metadata':{},'source':s.splitlines(True)})
def code(s):cells.append({'cell_type':'code','metadata':{},'source':s.splitlines(True),'execution_count':None,'outputs':[]})
md("# Q9/e98 · Anatomical support for local shoulder profile estimation\nOne actual CC0 Akane native Shoulder_Slim endpoint, 12 real source-assisted raster measurements, same four-control budget. Source qualifies; A/B both reject. This is a read-only executed evidence reader, not a rerun.")
code("""from pathlib import Path
import json, hashlib
R=Path('.')
def load(p): return json.loads((R/p).read_text())
def sha(p): return hashlib.sha256((R/p).read_bytes()).hexdigest()
q=load('neutral-qualification.json'); obs=load('observations/acquisition.json'); f=load('frozen/freeze.json'); r=load('evaluated/result.json')
assert sha('evaluated/result.json') == 'cab84536d9f9ad50bd1d1fc5aefd4a817d06ca88832cdf67622cba3485c1719e'
assert sha('frozen/freeze.json') == r['candidateFreezeSHA']
print('Source', q['actualSourceFBXSHA'], 'actual region', q['actualDomain'])
print('Source qualified:',obs['actualSourceQualifies'], '12 observed shifts RMS mm',obs['actualObservedDifferenceRMSMM'],'eligible scalar count',obs['actualScalarsAtLeast0_6MM'])
print('Same control budgets and actual convergence:', [(k,v['actualObjectiveCalls'],v['actualConverged']) for k,v in f['arms'].items()])
""")
md("## Actual fit VS original source truth\nNeutral is a legitimate baseline. A is four bounded spatial coefficients; B identical coefficients under source-neutral anatomical ownership support. Held actual author geometry and actual visible depth used only after candidates froze. Both solver failures retained.")
code("""v=r['actualDosePhysicalGeometry']['1.0']
for k in ['N','A','B']:
 print(k, 'core/local YZ',round(v[k]['coreActiveYZ']['RMSMM'],3), round(v[k]['localActiveYZ']['RMSMM'],3),'core/local XYZ',round(v[k]['coreActiveXYZ']['RMSMM'],3),round(v[k]['localActiveXYZ']['RMSMM'],3),'source observation MAE',round(r['actualTrain'][k]['MAEMM'],3))
 print('Held mask/depth:',r['actualHeldAggregate'][k])
print('Actual unmodeled X/outside:',r['actualSourceAuthorUnmodeled'])
print('Absolute passes:',r['actualAbsolutePasses'], 'Comparative:',r['actualComparativePasses'], 'B accepted?',r['actualRecommendB'])
""")
code("""for k,g in r['actualAbsoluteGates'].items(): print(k,g)
print('B incremental gates:',r['actualComparativeGates'])
for t,d in r['actualDosePhysicalGeometry'].items():
 print('dose',t, 'actual author relative neutral',d['T']['physicalRelativeNeutral'])
 for k in ['A','B']:
  print(k,'source-relative contacts',d[k]['physicalRelativeAuthor'],'boundary',d[k]['boundary'])
""")
md("## Actual source & frozen candidate renders\nFirst two rows source-assisted isolated train views; next three full-context held native camera clay. Geometry differences modest; visible source outcome not a whole-role result. All five held records are in result.json.")
code("""from IPython.display import Image, display
p='evaluated/actual-shoulder-profile-board.jpg'
assert sha(p)==r['actualBoardSHA']
display(Image(filename=str(R/p)))
""")
md("## Reproducible source and resources\nOriginal exact CC0 source supplied separately for authorized private replay. This package excludes original and candidate raw geometry, preserves code/controls/scalar-native receipts and actual generated figures. No new fit or rendering on notebook execution.")
code("""t=load('provenance-and-resources.json')
print({k:t[k] for k in ['computeHost','sourceInputTarBytes','sourceInputManifestCount','sourceNeutralS','sourceAcquireS','fitS','actualHeldEvalS','actualPerStagePeakRSSKiB','observedPeakSourceStudyBeforeSealMiB']})
print('Conclusion: owner support improves active local geometry and boundary, but strict gate, robust held depth and comparative acceptance fail.')
""")
# Execute the actual reader code with stock IPython display hooks; retain real outputs.
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
sh=InteractiveShell.instance();os.chdir(D);ns={};n=0
for cell in cells:
 if cell['cell_type']!='code':continue
 n+=1;cell['execution_count']=n
 with capture_output(display=True)as cap:exec(''.join(cell['source']),ns)
 if cap.stdout:cell['outputs'].append({'output_type':'stream','name':'stdout','text':cap.stdout.splitlines(True)})
 if cap.stderr:cell['outputs'].append({'output_type':'stream','name':'stderr','text':cap.stderr.splitlines(True)})
 for z in cap.outputs:cell['outputs'].append({'output_type':'display_data','data':z.data,'metadata':z.metadata})
# Ensure actual JPEG bytes present, not just a text placeholder.
assert any('image/jpeg' in o.get('data',{}) for c in cells for o in c.get('outputs',[]))
r={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.12'}},'nbformat':4,'nbformat_minor':5}
(D/'experiment.ipynb').write_text(json.dumps(r,indent=1)+'\n');print('executed reader cells',n)
