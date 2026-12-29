"""Reader of frozen actual source and result receipts only, no rerun."""
from pathlib import Path
import nbformat as n
from nbclient import NotebookClient
p=Path(__file__).resolve().parent
nb=n.v4.new_notebook(cells=[
n.v4.new_markdown_cell("""# Q9/e87 — Incremental exact strict-contact QA on actual source motion
**25/25 actual native source frames and 6/6 full canonical witnesses exact.** Single paired actual source benchmark 79.7404→19.4912 s, −75.56% (4.09×). [Prospective protocol](protocol.md) · [Actual source and scope](README.md)."""),
n.v4.new_code_cell("""from pathlib import Path
import json
from IPython.display import Image,display
q=json.loads(Path('receipts/source-qualification.json').read_text())
r=json.loads(Path('results/result.json').read_text())
for k,v in q['actualSourceCases'].items():
 print(k,'native V/T',v['actualNativeVT'],'fixed source sampled frames',len(v['states']),'known changed fraction',v['actualKnownChangedFaceFractionMeanTransitions'],'source canonical gained/lost',v['actualCanonicalSourceGainedPairs'],v['actualCanonicalSourceLostPairs'],'original sensitivity flag',v['sourceQualified'])"""),
n.v4.new_markdown_cell("""Original source qualification flags false/false/true preserved. Two Willow blocks are clean fixed-witness parity/performance controls; Sick actual authored head motion is genuine sensitive source. No sample skipped: same exact current radius-bucket full A, B first full then bit-identically unchanged original pairs retained and changed-face incident relations rechecked against all native faces."""),
n.v4.new_code_cell("""for k,z in r['actualCases'].items():
 print(k,'exact all native frames',z['exactFrameCount'],'of',z['framesCompared'],'direct canonical exact',z['actualFixedCanonicalChecks'])
 print('source strict counts',[x['strictPairCount']for x in z['A']['frames']],'source degenerate counts',[x['degenerateCount']for x in z['A']['frames']])
 print('actual time A/B s',[z[a]['totalAlgorithmSeconds']for a in ('A','B')],'ratio',z['timeRatio'],'exact expensive recheck calls',[z[a]['actualExactRecomputeCalls']for a in ('A','B')])"""),
n.v4.new_code_cell("""for k,z in r['actualCases'].items():
 print(k,'actual chronological source gained/lost occurrences',sum(x['originalStrictGained']for x in z['allActualSourceTransitionNovelLoss']),sum(x['originalStrictLost']for x in z['allActualSourceTransitionNovelLoss']))
 print('all actual per-frame gained/lost original identities equal',all(x['incrementalGainedExact']and x['incrementalLostExact']for x in z['allActualSourceTransitionNovelLoss']))
 print('B retained/recomputed actual strict pairs',[(x['unchangedRetainedPairs'],x['recomputedPairs'])for x in z['B']['frames']])
display(Image(filename='observations/actual-source-contact-witness.jpg'))"""),
n.v4.new_markdown_cell("""Actual source witness: gold visible changed native faces, red visibly winning newly strict original faces; hidden native contacts not displayed. Original exact source pair identity, including inherited source degenerate and changing contacts, governs result. No geometry modification or continuous swept claim."""),
n.v4.new_code_cell("""for k,z in r['actualCases'].items():
 print(k,'actual first full A/B',[z[a]['firstFullAlgorithmSeconds']for a in ('A','B')],'remaining A/B',[z[a]['subsequentTotalSeconds']for a in ('A','B')],'original raw query neighbor occurrences',[z[a]['actualRawNeighborOccurrences']for a in ('A','B')])
 print('all actual block gates',z['gates'])
print('Actual paired algorithm totals',r['actualTimedTotalsS'],'time ratio',r['actualAggregateTimeRatio'])
print('All aggregate gates',r['actualAggregateGates'])"""),
n.v4.new_markdown_cell("""Scoped positive. Correctness on this real suite and measured time separate from any generalized performance claim. Single paired measurement includes cache/first full/detection/merge; source decode and independent reference qualification excluded equally. No timing rerun, outcome-driven modifications, or canonical default activation.""")
],metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
NotebookClient(nb,timeout=120,resources={'metadata':{'path':str(p)}}).execute();n.write(nb,p/'experiment.ipynb')
