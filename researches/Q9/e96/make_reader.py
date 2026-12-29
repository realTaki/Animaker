"""Actual archived reader, no source, fit or held renderer execution."""
from pathlib import Path
import nbformat as n
from nbclient import NotebookClient
p=Path(__file__).resolve().parent
M=n.v4.new_markdown_cell;C=n.v4.new_code_cell
nb=n.v4.new_notebook(cells=[
M("""# Q9/e96 — Original native forefoot profile geometry
**A0/1, B0/1 strict; B8/9 comparative reject.** Actual longitudinal local profile substantially improves native central geometry compared with the shared global affine and untouched donor, but misses actual boundary and held mask limits. [Prospective fit](protocol.md) · [Source acquisition](acquisition-protocol.md) · [Evidence](README.md)."""),
C("""from pathlib import Path
import json
from IPython.display import Image,display
q=json.loads(Path('receipts/neutral-qualification.json').read_text())
s=json.loads(Path('receipts/acquisition.json').read_text())
f=json.loads(Path('receipts/freeze.json').read_text())
r=json.loads(Path('results/result.json').read_text())
print('Actual source native V/T',q['actualOriginalVT'],'local V/T',q['actualLocalV'],q['actualLocalIncidentT'],'core V/T',q['actualCoreV'],q['actualCoreIncidentT'])
print('Actual source observed support station changes',s['actualSourceObservationQualification'])
print('Actual known neutral Z station',q['actualKnownNeutralSourceTopProfile']['actualStationsM'])
print('Actual original source masks use known original neutral source positive foot face roster, not automatic segmentation.')
"""),
M("""A 4 global independent-axis affine coefficients; B four independent measured station affine fields with 16 coefficients (adds 12 controls), interpolated smooth longitudinally, same observed 16 extrema and same C1 spatial fade. Both keep original native Z and outside region/indices/rig/UV exact, actual Foot_Slim source dP never to fit, original source truth independent after both candidates frozen."""),
C("""n0=r['actualSourceNative']
print('Actual source known core active XY union',n0['actualCoreActiveUnionXYV'],'source native planar max mm',n0['actualTrueCoreXYMaxMM'])
print('Actual core XY neutral/A/B RMS mm',n0['actualNeutralCoreXY']['RMSMM'],*[v['actualCoreXY']['RMSMM']for v in r['arms'].values()])
print('Actual core XYZ neutral/A/B RMS mm',n0['actualNeutralCoreXYZ']['RMSMM'],*[v['actualCoreXYZ']['RMSMM']for v in r['arms'].values()])
print('Actual local XYZ neutral/A/B RMS mm',n0['actualNeutralLocalXYZ']['RMSMM'],*[v['actualLocalXYZ']['RMSMM']for v in r['arms'].values()])
print('Measured support MAE/max mm',[(a,v['actualSupportFit']['supportMAEMM'],v['actualSupportFit']['supportMaxMM'])for a,v in r['arms'].items()])
display(Image(filename='observations/actual-forefoot-board.jpg'))
"""),
C("""print('Source actually unmodeled Z RMS/max mm',n0['actualTrueCoreZMotionRMSMM'],n0['actualTrueCoreZMotionMaxMM'],'outside affected V and max mm',n0['actualTrueOriginalOutsideActiveV'],n0['actualTrueOriginalOutsideMaxMM'])
print('Original neutral held core IoU/depth mm',r['actualNeutralMeanHeldCoreIoU'],r['actualNeutralMeanHeldCoreDepthMM'])
for a,v in r['arms'].items():
 print(a,'native core bands XY RMS mm',[b['RMSMM']for b in v['actualCoreBandsXY']])
 print(a,'held IoU/depth',v['actualMeanHeldCoreIoU'],v['actualMeanHeldCoreDepthMM'],'boundary',v['boundary'])
 print(a,'actual source-relative physical',v['physical'])
"""),
M("""B measured local shape and held depth improve significantly, but held owner mask .92039 is below .97 and native geometric edge-turn max15.94° exceeds15°. Relative actual boundary max increases 5.20° above A, beyond +5° allowance. Original source Z/outside and individual toe shape not fitted; both original source-relative strict and degen zero, not a full-foot or dynamic safety result."""),
C("""for a,v in r['arms'].items():
 print(a,'absolute',v['absolutePass'],'failed gates',[k for k,b in v['gates'].items()if not b])
print(json.dumps(r['relative'],indent=2))
"""),
M("""**Practical result:** actual sparse profile field is useful for changing measured central geometry (44.63% lower local active XY error vs A and 53.59% lower than donor); no accepted whole local geometry. The physical boundary and more complete independent longitudinal/visible measurement remain distinct problems. No post-held retuning, new identity, pose/rig/runtime, full-foot or art acceptance; original source same known donor and prior lineage exposure disclosed.""")
],metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
NotebookClient(nb,timeout=120,resources={'metadata':{'path':str(p)}}).execute();n.write(nb,p/'experiment.ipynb')
