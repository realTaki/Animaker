"""Execute append-only evidence cells for current Q5/e1 reader, never fit or rerender."""
from pathlib import Path
import json,os
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
D=Path(__file__).resolve().parent;os.chdir(D);cells=[]
def md(s):cells.append({'cell_type':'markdown','metadata':{},'source':s.splitlines(True)})
def code(s):cells.append({'cell_type':'code','metadata':{},'source':s.splitlines(True),'execution_count':None,'outputs':[]})
md("## Follow-up: real source-confirmed semantic identity conflicts (retrospective)\nOriginal coherent-negative Fischl evidence remains above. The existing actual GirlA native source and original Q3/e12 AI recolor contain genuine identity conflicts including both opposite-side color IDs visibly swapped, not physical geometry mirrored. Actual prior source exposure, so this is a retrospective cross-e positive check, independent of the new proxy fit.")
code("""from pathlib import Path
import json,hashlib
P=Path('positive-conflicts') if Path('positive-conflicts').is_dir() else Path('.')
def read_ext(f):return json.loads((P/f).read_text())
def sha_ext(f):return hashlib.sha256((P/f).read_bytes()).hexdigest()
q=read_ext('qualification.json');r=read_ext('evaluated/result.json')
assert sha_ext('evaluated/result.json')=='8c17e5712a35e31f762c94a1cdd6c75d12bc875acb107ba6f600631c72a5422d'
assert sha_ext('candidate/freeze.json')==r['actualCandidateFreezeSHA']
print('Source qualification:',q['sourceQualified'],'12 distinct actual source native raster replay max pixel diff',max(v['actualRasterLabelPixelDifference'] for v in q['sourceActualNativeCamerasReplayed'].values()))
print('Known generated held positives/unknown/negatives and true opposite swaps:',q['primaryGeneratedPositiveCount'],q['primaryGeneratedUnknownCount'],q['primaryGeneratedNegativeCount'],q['primaryOppositeSwapCount'])
print('Source native fit:',q['nativeTraining'])
print('Actual bounded original fit:',read_ext('candidate/fit-summary.json')['actualFitRows'])
""")
code("""for m in ('A0','A1','B'):
 native=r['nativeCoherentControls'][m];ai=r['generatedHeldKnownPositive'][m]
 print(m,'native false flags',native['falseConflicts'],'coverage',native['coverage'],'positive flags',ai['truePositiveFlags'],'positive n',ai['knownPositiveN'],'opposite swaps',ai['oppositeSwapFlags'],'AI positive coverage',ai['knownPositiveDecisionCoverage'],'AI precision',ai['sameSheetPrecision'])
print('Native source localization:',r['nativeLocalization'])
print('Actual extension gates:',r['gates'],'passed',r['passed'],'/',r['totalGates'])
print('Actual generated anchor-angle negatives (descriptive):',r['generatedFrontDescriptiveAnchor'])
for v in r['actualRows']:
 if v['kind']=='generated' and v['truth']=='positive':print('actual known-conflict row',v['view'], v['cue'], v['decisions'],'IoU',v['actualVisibleIoU'],'centroid',v['actualVisibleCentroidErrorPx'])
""")
md("### Actual evidence\nTwo genuinely swapped rear semantic IDs. Notice the incorrect B decision accepting ID4 based on tiny overlap despite centroid displacement >210px. This measures detection limitation; no statement regarding physical chirality or corrected geometry.")
code("""from IPython.display import display,Image
for f,k in [('evaluated/actual-rear-swap.jpg','actualRearBoardSHA'),('evaluated/actual-positive-comparison.jpg','actualBoardSHA')]:
 assert sha_ext(f)==r[k]
 display(Image(filename=str(P/f)))
""")
md("### Scoped conclusion\nThe original coherent-negative result remains positive, but new true semantic conflict sensitivity fails: A1 2/5 versus B1/5. Native coherent false flags2→0 on10. Held AI has no known negatives, precision undefined; five ambiguous generated observations are not truth negatives. One existing reader collects both results; do not adopt any-overlap confidence claim or equate this with physical chirality correction.")
sh=InteractiveShell.instance();ns={};n=0
for c in cells:
 if c['cell_type']!='code':continue
 n+=1;c['execution_count']=n
 with capture_output(display=True)as cap:exec(''.join(c['source']),ns)
 if cap.stdout:c['outputs'].append({'output_type':'stream','name':'stdout','text':cap.stdout.splitlines(True)})
 if cap.stderr:c['outputs'].append({'output_type':'stream','name':'stderr','text':cap.stderr.splitlines(True)})
 for z in cap.outputs:c['outputs'].append({'output_type':'display_data','data':z.data,'metadata':z.metadata})
assert sum('image/jpeg'in o.get('data',{})for c in cells for o in c.get('outputs',[]))==2
(D/'reader-append-cells.json').write_text(json.dumps({'scope':'append these Jupyter cells, with original outputs, to Q5/e1 existing notebook; no second Notebook','executedCodeCells':n,'cells':cells},indent=1)+'\n');print('executed append cells',n)
