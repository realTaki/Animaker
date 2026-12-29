"""Reader only: sealed source-safe observations and native result receipts, no target reacquisition/fit."""
from pathlib import Path
import nbformat as n
from nbclient import NotebookClient
p=Path(__file__).resolve().parent
nb=n.v4.new_notebook(cells=[
n.v4.new_markdown_cell("""# Q9/e78 — Actual native regional size interpolation
**A1/3 B1/3 absolute; B5/7 comparative rejects.** Same lawful CC0 Akane source actual authored Slim, neutral, Large. Independent actual Medium author field is omitted from candidate calibration; same-source prior exposure and isolated real mask acquisition disclosed. [Prospective lock](protocol.md) · [Actual source, results and limitations](README.md)."""),
n.v4.new_code_cell("""import json
from pathlib import Path
from IPython.display import Image,display
r=json.loads(Path('results/result.json').read_text())
q=json.loads(Path('receipts/source-qualification.json').read_text())
f=json.loads(Path('receipts/freeze.json').read_text())
for k,v in r['actualMeasuredBracketQualification'].items():
 print(k,'known Slim/N/L mm', [round(x,3)for x in v['knownStateScalarMM']], 'original M',round(v['actualTargetObservedScalarMM'],3),'eligible',v['eligible'],v['reason'])"""),
n.v4.new_markdown_cell("""Same actual observed scalar mean six raster widths, same known native displacement anchors, no free geometry search. A piecewise linear, B PCHIP. Author LowerArm_M lies above L in actual observation and abstains. Candidate fit reads only genuine original observed masks plus known anchors, does not request native target M array. True independent original native M evaluated only after candidate freeze."""),
n.v4.new_code_cell("""for k,c in r['cases'].items():
 print(k,'true active/unsupported/union V',c['actualSourceTrueTargetActiveV'],c['actualSourceTrueTargetUnsupportedActiveV'],c['actualSourceCandidateActiveUnionV'])
 print('A/B active native RMS mm',[c[a]['activeUnion']['RMSMM']for a in ('A','B')],'p95mm',[c[a]['activeUnion']['p95MM']for a in ('A','B')],'absolute',[c[a]['absolutePass']for a in ('A','B')])
display(Image(filename='observations/actual-clay-board.jpg'))"""),
n.v4.new_code_cell("""for k,c in r['cases'].items():
 print(k,'true held views',len(c['actualEligibleHeldViews']),'mean mask IoU',[c[a]['actualMeanEligibleHeldMaskIoU']for a in ('A','B')],'mean depth mm',[c[a]['actualMeanEligibleHeldDepthMAEMM']for a in ('A','B')],'actual scalar residual mm',[c[a]['actualSourceScalarResidualMM']for a in ('A','B')])
display(Image(filename='observations/actual-mask-board.jpg'))"""),
n.v4.new_markdown_cell("""Three qualified real author targets × five fresh held views. Both match silhouette/depth gates, but both fail actual local native thigh/calf error. Whole native V RMS is not the locked localized diagnostic."""),
n.v4.new_code_cell("""for k,c in r['cases'].items():
 print(k,'inherited source actual counts',c['actualInheritedSourcePhysical'],'A/B novel',[c[a]['actualNovelOccurrences']for a in ('A','B')])
 print('A/B all native RMS mm',[c[a]['allNativeV']['RMSMM']for a in ('A','B')])
print('native exact independent source decoder',r['actualSourceIndependentNativeDecoderExact'])
print('actual fit seconds',f['actualCandidateInterpolationAndSidecarSec'])
print('actual evaluator seconds',r['elapsedS'])"""),
n.v4.new_code_cell("""print(json.dumps(r['relative'],indent=2))"""),
n.v4.new_markdown_cell("""The extra interpolation model gives only a 1.47% mean active gain (required ≥20% and ≥.10 mm); scalar noninferiority fails. Strong baseline A preferred within this source and measurement. No generic interpolation failure, cross-identity inverse, platform/animation claim, retune, model or default changes. Source-safe reader replays evidence arithmetic only; optional replay script requires the actual authorized original source archive.""")
],metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
NotebookClient(nb,timeout=120,resources={'metadata':{'path':str(p)}}).execute()
n.write(nb,p/'experiment.ipynb')
