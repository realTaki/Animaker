"""Frozen reader only, no source reacquisition, geometry rerun or target scoring."""
from pathlib import Path
import nbformat as n
from nbclient import NotebookClient
p=Path(__file__).resolve().parent
nb=n.v4.new_notebook(cells=[
n.v4.new_markdown_cell("""# Q9/e84 — Actual native hidden garment bilateral shape functions
**A0/2, B2/2 absolute; B8/8 comparative.** Two genuine source input patterns, one original donor and same significant shared support. [Prospective protocol](protocol.md) · [Source and scope](README.md)."""),
n.v4.new_code_cell("""from pathlib import Path
import json
from IPython.display import Image,display
q=json.loads(Path('receipts/source-qualification.json').read_text())
r=json.loads(Path('results/result.json').read_text())
print('Actual original source topology',q['actualOriginalNeutralVT'])
print('Known source input identity groups',q['actualInputFieldIdentityGroups'])
for k,z in q['targets'].items():
 s=q['knownUnilateralSupportRows'][k]
 print(k,'known active L/R',s['leftActiveV'],s['rightActiveV'],'EXACT nonzero bit-identical rows',s['exactCommonNonzeroV'],'significant',s['significantCommonV'],'max mm',s['actualKnownOverlapMaxMM'])
 print('Actual source neutral assembled and isolated known face support',z['actualSourceDevVisibility'])"""),
n.v4.new_markdown_cell("""A adds actual known left+right. B assigns exactly identical nonzero source tuple once; every other row identical A/B. True original bilateral source held until candidate freeze, source original matching Body host used identically in evaluator. Source qualification and native author key scope disclosed. The significant region is hidden in assembled source; isolation is diagnostic of actual owner, not display deletion."""),
n.v4.new_code_cell("""for k,z in r['cases'].items():
 print(k,'actual source true activeV',z['actualTrueClothesActiveV'],'true significant shared activeV',z['actualTrueSharedActiveV'])
 print('A/B significant native RMS mm',[z[a]['significantExactOverlap']['RMSMM']for a in ('A','B')],'active union',[z[a]['actualNativeActiveUnion']['RMSMM']for a in ('A','B')],'all V',[z[a]['allGarmentNativeV']['RMSMM']for a in ('A','B')])
 print('Actual held source isolated support',z['actualIsolatedEligibleYaws'],'A/B isolated IoU',[z[a]['meanIsolatedIncidentIoU']for a in ('A','B')],'depth mm',[z[a]['meanIsolatedIncidentDepthMM']for a in ('A','B')])
display(Image(filename='observations/actual-isolated-board.jpg'))"""),
n.v4.new_code_cell("""for k,z in r['cases'].items():
 print(k,'actual source max incident assembled pixels',max(v['sourceIncidentVisiblePixels']for n,v in z['sourceViews'].items() if not n.startswith('isolated')))
 print('Actual assembled max RGB clay diff A/B',[max(v['actualFullCropRGBMAE']for n,v in z[a]['views'].items()if not n.startswith('isolated'))for a in ('A','B')])
display(Image(filename='observations/actual-local-board.jpg'))
display(Image(filename='observations/actual-full-board.jpg'))"""),
n.v4.new_markdown_cell("""Actual hidden native difference is large, while the complete assembled image is identical: do not award visible aesthetic improvement. Physical source contact counts inherited; both A/B preserve exact selected pair/degenerate identity here."""),
n.v4.new_code_cell("""for k,z in r['cases'].items():
 print(k,'actual source inherited selected contacts',z['actualSourcePhysical'],'A/B novel',[z[a]['novelOccurrences']for a in ('A','B')],'absolute',[z[a]['absolutePass']for a in ('A','B')])"""),
n.v4.new_code_cell("""print(json.dumps(r['relative'],indent=2))
print('actual native independent source decoder exact',r['actualOriginalIndependentNativeTargetAndNeutralDecodeExact'])
print('actual evaluator seconds',r['elapsedS'])"""),
n.v4.new_markdown_cell("""Strong narrow actual known-source mechanism: distinguish a shared exact native displacement from independent shape effects; no claim of general morph-weight coalescing, application of this rule to unrelated functions, collision repair, visible art, Unity or prefab runtime, and no candidate/target retune.""")
],metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
NotebookClient(nb,timeout=120,resources={'metadata':{'path':str(p)}}).execute();n.write(nb,p/'experiment.ipynb')
