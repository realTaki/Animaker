"""Reader of frozen actual source-bank evidence, no rendering or candidate rebuild."""
from pathlib import Path
import nbformat as n
from nbclient import NotebookClient
p=Path(__file__).resolve().parent
nb=n.v4.new_notebook(cells=[
n.v4.new_markdown_cell("""# Q9/e82 — Exact native shape-function payload interning
**2/2 sources, all eight actual stored-field and source-relative gates pass.** This shares physical encoded bytes, not independently named controls. [Prospective protocol](protocol.md) · [Source and evaluation scope](README.md)."""),
n.v4.new_code_cell("""from pathlib import Path
from IPython.display import Image,display
import json
q=json.loads(Path('receipts/source-qualification.json').read_text())['sourceCases']
f=json.loads(Path('receipts/freeze.json').read_text())['actualCandidates']
r=json.loads(Path('results/result.json').read_text())
for k,z in q.items():
 print(k,'actual native named controls',z['actualNativeChannelCount'],'unique typed I/P/N',z['actualUniquePayloadCount'],'known raw savings including independent FullWeights',z['actualSourceKnownDataSavingsFraction'])
 print('actual duplicate groups (including empty/dummy fields)',len(z['actualDuplicateGroups']),'nonzero groups',sum(x['actualNonzeroDP']for x in z['actualDuplicateGroups']))
 print('actual source original independent clip aliases',[(n,v['actualAliasNonzeroKeyNames'])for n,v in z['actualNativeOriginalClips'].items()])"""),
n.v4.new_markdown_cell("""A same already sparse records independently stored. B same records, source metadata, independently addressed original FullWeights and independent clip names; only I/P/N dtype/shape and exact raw bytes permit sharing physical refs. Raw encoded native Normals are opaque, not interpreted as an additive normal model."""),
n.v4.new_code_cell("""for k,z in f.items():
 print(k,'actual serialized bytes A/B',[z[a]['fileBytes']for a in ('A','B')],'whole-bank saving',r['cases'][k]['actualArchiveGain'],'actual independently retained FullWeights refs',[z[a]['actualIndependentFullWeightRefs']for a in ('A','B')])
 print('data pool A/B',[z[a]['actualDataPoolBytes']for a in ('A','B')],'metadata/header',[z[a]['metadataAndHeaderBytes']for a in ('A','B')])
 print('actual encode+write and read+verify s',[(a,z[a]['encodeWriteSeconds'],z[a]['readAndExactVerifySeconds'])for a in ('A','B')])"""),
n.v4.new_code_cell("""for k,z in r['cases'].items():
 print(k,'original native endpoint exact counts',z['actualNativeEndpointExactCount'])
 for x in z['actualHeldCases']:
  print(x['actualSourceClip'],x['timeSeconds'],'active V',x['actualMovedV'],'actual inherited source strict/deg',x['actualSourcePhysical'],'A/B new identities',[(a,{n:v['new']for n,v in x['physical'][a].items()})for a in ('A','B')])
display(Image(filename='observations/actual-source-pose-board.jpg'))"""),
n.v4.new_markdown_cell("""Original source actual pose geometry is exactly retained, including inherited source intersections/degeneracies visible in clay. Eight actual author states at two novel diagnostic views each; source clip math, not Unity runtime or shading. Original source known, held output verifies storage only. Copy-on-write uses a different known original encoded payload in a temporary isolated named slot; no geometry edit or new source evaluated."""),
n.v4.new_code_cell("""for k,z in r['cases'].items():
 print(k,'A COW',z['copyOnWrite']['A'])
 print(k,'B COW',z['copyOnWrite']['B'])"""),
n.v4.new_code_cell("""for k,z in r['cases'].items():
 print(k,'passed gates',sum(z['gates'].values()),'of',len(z['gates']),z['gates'])
print('Overall actual source banks',r['passCount'],'of',r['actualQualifiedCases'])
print('evaluate seconds',r['elapsedS'])"""),
n.v4.new_markdown_cell("""Scoped positive: share exact encoded payload references only; preserve all original named semantic slot identities and independent weights, copy-on-write before a named edit. No model geometry, source, shipped format, renderer/GPU, importer or runtime activation; source-safe code and actual lawful CC0 source visual/metrics only.""")
],metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
NotebookClient(nb,timeout=120,resources={'metadata':{'path':str(p)}}).execute();n.write(nb,p/'experiment.ipynb')
