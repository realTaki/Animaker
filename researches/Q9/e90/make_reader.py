"""Executed reader from immutable source/actual result, no acquisition, fit, held rerun."""
from pathlib import Path
import nbformat as n
from nbclient import NotebookClient
p=Path(__file__).resolve().parent
nb=n.v4.new_notebook(cells=[
n.v4.new_markdown_cell("""# Q9/e90 — Actual native neck spatial profile from sparse observations
**A1/2 B1/2 absolute; B7/8 comparative rejects.** Both direct geometry shapers substantially improve the central neck from neutral but the stronger Slim change fails actual transition angle. [Original acquisition lock](acquisition-protocol.md) · [Prospective fit protocol](protocol.md) · [Source and actual results](README.md)."""),
n.v4.new_code_cell("""from pathlib import Path
import json
from IPython.display import Image,display
q=json.loads(Path('receipts/neutral-qualification.json').read_text())
a=json.loads(Path('receipts/acquisition.json').read_text())
r=json.loads(Path('results/result.json').read_text())
print('Actual native neutral density',q['actualFixedLocalV'],q['actualFixedCoreV'],'incident triangles',q['actualFixedLocalIncidentT'],q['actualFixedCoreIncidentT'],'actual 8-band counts',q['actualEightYBandNativeV'])
print('Original provisional 80V miss retained',q['actualProvisionalSourceOnlyMinimum80Miss'],'actual neutral star sections',len(q['actualKnownNeutralSections']))
for k,z in a['actualSourceCases'].items(): print(k,z['actualObservationQualification'])
"""),
n.v4.new_markdown_cell("""Same original source masks, sixteen actual measured support controls, original neutral center axis, C1 Hermite spatial transition with zero endpoint value and slope. A independent axis affine, B preserves native center-relative direction with ellipse radial scale. Original Y and outside fixed region exact, no original target geometry dictionary to fit. True original author source dP after A/B freeze, original neutral and target readback independent."""),
n.v4.new_code_cell("""for k,z in r['cases'].items():
 print(k,'neutral/A/B actual core RMS mm',z['neutralCoreActive']['RMSMM'],*[z[a]['actualCoreActive']['RMSMM']for a in ('A','B')])
 print('A/B actual improvement over neutral',[z[a]['actualCoreGainVsNeutral']for a in ('A','B')])
 print('true original unmodeled Y RMS/max mm',z['actualTruthCoreYMotionRMSMM'],z['actualTruthCoreYMotionMaxMM'],'outside native active V / max mm',z['actualOriginalUnmodeledOutsideActiveV'],z['actualOriginalUnmodeledOutsideMaxMM'])
display(Image(filename='observations/actual-held-neck-board.jpg'))"""),
n.v4.new_code_cell("""for k,z in r['cases'].items():
 print(k,'A/B input bound MAE mm',[z[a]['actualReproducedInput']['actualSupportBoundMAEMM']for a in ('A','B')])
 print('A/B held core IoU and depth mm',[(z[a]['actualMeanHeldIoU'],z[a]['actualMeanHeldDepthMM'])for a in ('A','B')])
 print('A/B actual boundary p95/max change',[ (z[a]['actualBoundaryTurn']['actualP95AbsoluteDihedralChangeDeg'],z[a]['actualBoundaryTurn']['actualMaxAbsoluteDihedralChangeDeg'])for a in ('A','B')])
 print('source inherited native physical',z['actualSourceInheritedPhysical'],'A/B novel source-relative',[(a,{n:q['new']for n,q in z[a]['actualSourceRelativePhysical'].items()})for a in ('A','B')])"""),
n.v4.new_markdown_cell("""Actual larger Slim transition fails max15° gate despite analytic smooth endpoint derivatives. Native original author outside region and Y variation remain unmodeled; no new source-relative strict native pair. Medium both pass. Actual observed sparse profile is useful central native geometry, but not full neck/rim or body reconstruction."""),
n.v4.new_code_cell("""for k,z in r['cases'].items():
 print(k,'actual absolute A/B',[z[a]['absolutePass']for a in ('A','B')],'failed gates',[(a,[n for n,v in z[a]['gates'].items()if not v])for a in ('A','B')])
print(json.dumps(r['relative'],indent=2))"""),
n.v4.new_markdown_cell("""Relative B7/8: mean actual native active core RMS A.496430→B.531989mm (radial worse 7.16%). Simpler A preferred for these actual sparse measurements. No postheld retune, source geometry, role/default or importer activation. Original source same donor; no arbitrary new identity, full head, body, noisy-camera or rig proof.""")
],metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
NotebookClient(nb,timeout=120,resources={'metadata':{'path':str(p)}}).execute();n.write(nb,p/'experiment.ipynb')
