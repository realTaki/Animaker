"""Single executed archived reader; reads existing original receipts and actual board only."""
from pathlib import Path
import nbformat as n
from nbclient import NotebookClient
p=Path(__file__).resolve().parent
M=n.v4.new_markdown_cell;C=n.v4.new_code_cell
nb=n.v4.new_notebook(cells=[
M("""# Q9/e93 — Actual native hand planar geometry
**A0/1, B0/1 strict; B8/9 comparative reject.** Real observed fingertip errors improve with additional native digit controls, but the unchanged donor still has lower true local geometry error. [Original protocol](protocol.md) · [Source acquisition](acquisition-protocol.md) · [Actual result](README.md)."""),
C("""from pathlib import Path
import json,statistics
from IPython.display import Image,display
q=json.loads(Path('receipts/neutral-qualification.json').read_text())
s=json.loads(Path('receipts/neutral-seam-qualification.json').read_text())
f=json.loads(Path('receipts/freeze.json').read_text())
o=json.loads(Path('receipts/acquisition.json').read_text())
r=json.loads(Path('results/result.json').read_text())
print('Exact known native source geometry V/T:',q['actualOriginalNativeVT'])
print('Qualified original actual target raster:',o['actualTargetObservationQualification'])
print('Known original dominant native digit row counts:',s['actualKnownDominantDigitV'])
print('Known same-owner exact seam groups:',s['originalKnownCoincidentGroupCount'])
print('Fixed shared observation budget: 14 scalar coordinates, actual C1 wrist fade, fixed original native Y and outside.')
"""),
M("""A fits four wrist-anchored planar affine coefficients; B retains that exact global field and adds ten source-observed digit tip residual controls blended by original native digit ownership and longitudinal smoothstep. Same observations, more controls in B. No author target geometry/dP fitting; original source isolated acquisition mask and independent true geometry evaluation after frozen A/B. Native rig and all other attributes unchanged. Actual original source one known donor, prior same-source exposure, not an unseen identity."""),
C("""n0=r['actualNativeSource']
print('Actual source and neutral native active:',n0['actualTrueLocalPlanarActiveV'],n0['actualTrueLocalFullActiveV'])
print('Actual original neutral / A / B planar RMS mm:',n0['actualNeutralBaselinePlanar']['RMSMM'],*[a['activeLocalPlanar']['RMSMM']for a in r['arms'].values()])
print('Actual original neutral / A / B full3D RMS mm:',n0['actualNeutralBaselineFull']['RMSMM'],*[a['activeLocalFull3D']['RMSMM']for a in r['arms'].values()])
print('Observed input support errors mm:',[(a,v['actualInputMeasurement']['actual14ScalarMAEMM'],v['actualInputMeasurement']['actualTipEuclideanMAEMM'])for a,v in r['arms'].items()])
print('Per native known dominant digit planar RMS mm:',{a:{k:x['RMSMM']for k,x in v['perKnownDigitPlanar'].items()}for a,v in r['arms'].items()})
display(Image(filename='observations/actual-hand-geometry-board.jpg'))
"""),
M("""Actual source top/front/oblique board, all derived from this native author endpoint. Neither fitted field improves native active true planar geometry relative to the donor; B only improves on A. The original true native source local Y motion and outside changes are still unmodeled. The apparent reduction of total strict contacts masks new original pair IDs."""),
C("""print('Source unmodeled original native local Y RMS/max mm:',n0['actualTrueLocalYMotionRMSMM'],n0['actualTrueLocalYMotionMaxMM'])
print('Source unmodeled native outside active rows/max mm:',n0['actualOriginalGlobalOutsideActiveV'],n0['actualOriginalGlobalOutsideMaxMM'])
print('Actual neutral held local mean IoU / depth mm:',*(statistics.mean(v[k]for v in r['actualNeutralHeldViews'].values())for k in ('actualLocalMaskIoU','actualLocalCommonDepthMM')))
print('Actual original source inherited strict:',n0['actualOriginalInheritedSelectedPhysical'])
for a,v in r['arms'].items():
 print(a,'held local IoU/depth',v['meanHeldLocalIoU'],v['meanHeldLocalDepthMM'])
 print(a,'actual strict source-relative', {k:x for k,x in v['physical']['strict'].items()if k!='newNativeIDs'},'boundary',v['boundary'],'seam',v['seam'])
"""),
C("""for a,v in r['arms'].items():
 print(a,'absolute pass',v['absolutePass'],'failed',[k for k,g in v['gates'].items()if not g])
print('Relative:',json.dumps(r['relative'],indent=2))
"""),
M("""**Verdict:** both reject. B improves source-input and all five real native digit RMS relative to A, but its 13.54% planar gain over A misses the locked 15% threshold. Both also worsen true native planar geometry compared to original neutral, miss held visible geometry/depth, and introduce ten novel strict pair IDs. One sparse top projection does not suffice for this local hand surface. No postheld adjustment, production, rig, new identity or runtime claim.""")
],metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
NotebookClient(nb,timeout=120,resources={'metadata':{'path':str(p)}}).execute();n.write(nb,p/'experiment.ipynb')
