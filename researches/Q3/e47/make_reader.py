"""Source-safe STOP reader, no original native mesh, camera rerender, candidate or held eval."""
from pathlib import Path
import nbformat as nb
from nbclient import NotebookClient
D=Path(__file__).resolve().parent;m=nb.v4.new_markdown_cell;c=nb.v4.new_code_cell
n=nb.v4.new_notebook(cells=[
m('# Q3/e47 — Actual native curved ahoge fixed-root qualification\n**SOURCE STOP 0/2; no A/B result.** Real original author Akane length variants fail fixed neutral root premise. [Locked protocol](protocol.md) · [source and scope](README.md).'),
c("import json\nfrom pathlib import Path\nfrom IPython.display import display,Image\nq=json.loads(Path('receipts/source-qualification.json').read_text());r=json.loads(Path('results/qualification-stop.json').read_text())\nprint('actual native V/T',q['sourceNativeVAndT'],'original ring sizes',q['sourceNativeRingSizes'],'source native arc/chord mm',q['sourceActualNativeCenterlineLengthMM'],q['sourceActualNeutralRootTipChordMM'])\ndisplay(Image(filename='observations/actual-neutral-native-ring-board.jpg'))"),
m('Original planned A chord axial deformation vs B centerline length function, same root fixed and one λ parameter, same 141 candidate hypotheses and two actual source silhouette inputs. Actual genuine source author endpoints only, no manufactured shape. Eligibility before any fitting.'),
c("for k,v in r['sourceProperOriginalShapeStateEvidence'].items():\n print(v['actualSourceAuthoredChannel'],'true source root drift mm',v['originalSourceRootDriftMM'],'max true source motion mm',v['originalSourceNativeMaxMotionMM'],'actual ordinary silhouette changes',[x['ordinarySilhouetteChangedPixels']for x in v['actualTrainViews'].values()],'clipped views',v['actualClippedViews'])\ndisplay(Image(filename='observations/actual-source-qualification-stop-board.jpg'))"),
c("print('Actual source eligible',r['actualEligibleCount'],'/',r['actualOriginalSourceTargetCount'],'no A/B fit',r['A_BCandidateFitNotExecuted'],'no held actual target images',r['heldOriginalTargetImagesNotAcquired'])\nprint('Original source prelock',r['actualSourceObservationLockSHA'])\nprint(r['scope'])"),
m('Both genuine source root drifts >2mm. Long source also exceeds locked training crop. Real outline signal strong, no candidate or true held metric. Source qualification failure, not proof fixed-root length family generally bad or B vs A. No post-hoc gauge adjustment.')
],metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.14'}})
NotebookClient(n,timeout=90,kernel_name='python3',resources={'metadata':{'path':str(D)}}).execute();nb.write(n,D/'experiment.ipynb')
