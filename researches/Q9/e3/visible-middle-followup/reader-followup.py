from pathlib import Path
import sys,nbformat as n
from nbclient import NotebookClient
D=Path(__file__).resolve().parent;canon=Path(sys.argv[1]);old=canon/'researches/Q9/e3/experiment.ipynb'
m=n.v4.new_markdown_cell;c=n.v4.new_code_cell
cells=[
m('## Follow-up: actual native sleeve half-wrap, visible middle guide\n**Comparative 2/2, absolute B3/6 reject (A1/6).** Original two-border wide-wrap tests retained. Distinct real CC0 Akane PC1.1 sleeve; calibrated actual visible source observations and exact existing attachments, no oversized capsules or target interior geometry to fit.'),
c("import json\nfrom pathlib import Path\nfrom IPython.display import display,Image\nS=Path('visible-middle-followup') if Path('visible-middle-followup').exists() else Path.cwd()\nq=json.loads((S/'patch-qualification.json').read_text())\np=json.loads((S/'prepare-receipt.json').read_text())\nv=json.loads((S/'visibility-qualification.json').read_text())\nprint(q,p['input_scope'])\nprint('Visible rail observations',v['eligible_by_rail'],'middle 2D marks',p['all_visible_marks_added_middle'])"),
m('Actually observed calibrated native source training views: oracle-visible label projection, no hidden points used. Exact existing 60 attachment vertices separately known for both arms; B alone receives 13 non-boundary middle guide nodes.'),
c("display(Image(filename=str(S/'actual-observed-rails.jpg')))"),
c("r=json.loads((S/'result.json').read_text())\nprint('Frozen prereg',r['prereg_sha256'],'candidate freeze',r['candidate_freeze_sha256'])\nfor k,z in r['summary'].items():\n print(k,'absolute',z['pass_count'],'/',z['gate_count'],'mean unseen RMS',z['mean_unseen_RMS_mm'],'IoU',z['mean_iou'],'seam p95 error',z['seam_turn_error_p95_max_deg'])\n print(z['absolute_gates'])\nprint(r['comparative'])"),
m('Actual stock native source/A/B comparison. Blue is the same 448-triangle selected material chart. A loses actual sleeve roundness; B largely restores it; still native source-relative physical failures in flexion.'),
c("display(Image(filename=str(S/'actual-comparison.jpg')))"),
m('Actual worst held silhouette view and physical diagnosis, not a new fit.'),
c("d=json.loads((S/'failure-diagnosis.json').read_text())\nprint('Worst',d['worst_held_pose'],d['worst_camera'],d['worst_B_iou'])\nprint(d['lost_source_visible_pixels_by_actual_candidate_owner'])\nprint('Bend90 B opposite face',next(x for x in d['physical_rows']if x['pose']=='Bend90')['B']['opposite_details'])\ndisplay(Image(filename=str(S/'actual-worst-mask.png')))"),
m('The middle guide adds genuinely useful shape information at matched native topology; one extra guide does not resolve all local elbow folds/body contact. New paired source visible cross-section or pose/contact correction would be a distinct method. Strict negative preserved; no universal garment art/physical claim.')
]
nb=n.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'}})
NotebookClient(nb,timeout=90,kernel_name='python3',resources={'metadata':{'path':str(D)}}).execute();n.write(nb,D/'experiment-followup.ipynb')
original=n.read(old,as_version=4);old_cells=original.cells.copy();original.cells.extend(nb.cells);assert original.cells[:len(old_cells)]==old_cells
n.write(original,D/'experiment-combined.ipynb')
