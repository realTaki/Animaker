from pathlib import Path
import nbformat as n
from nbclient import NotebookClient
D=Path(__file__).resolve().parent;R=D.parent
m=n.v4.new_markdown_cell;c=n.v4.new_code_cell
nb=n.read(R/'C-followup/experiment-combined.ipynb',as_version=4)
nb.cells.extend([
m('## Follow-up D: source-independent relative two-face separation, original qualification STOP\nAll previous 33 states are now known development regression. Native target pair [297,2314] is nearly tangent even at neutral rest; lateral neutral contact is inherited. Actual separating direction is a corresponding edge-cross axis, not a static global normal. The 78-row harmonic local field gives opposite ±1 at the actual two face supports, fixed outside C and all 128 openings; applies only the original Spine_L key. One deterministic .030mm amplitude, no author garment targets used.'),
c("DD=Path('D-followup')\npre=json.loads((DD/'physical-feasibility.json').read_text())\nauth=json.loads((DD/'historical-author-overlap.json').read_text())\nprint('Original preflight qualified?',pre['qualified'],pre['gates'])\nprint('Targeted positive gap all active, min mm',pre['active_gap_min_mm'])\nprint('Actual body-anchor gap mm',pre['body_anchor_gap_min_mm'],'< .500000')\nprint('Historical alternate source-relative new contacts',auth['alternate_source_new_count'],'old states',len(auth['states']))\ndisplay(Image(filename=str(DD/'actual-diagnostic-board.png')))"),
m('The original pre-export qualification STOP is binding and not rewritten. Because the submicron anchor breach was small and the alternate contact was actually an existing source-author pair, a separately authorized **diagnostic-only** exact .030mm export was frozen, without changing a threshold or amplitude. Actual 12 fresh shape/pose combinations were then evaluated; no promotion or further candidate.'),
c("dres=json.loads((DD/'result-d.json').read_text())\nprint('Original qualification',dres['original_qualification']['verdict'])\nprint('Subsequent source-relative diagnostic',dres['diagnostic_source_relative_verdict'])\nprint('Actual anchor guard mm',dres['actual_exported_anchor_guard'])\nprint('Generated amplitude mm',dres['D_amplitude_mm'])\nprint('D candidate SHA',dres['native_glbs']['D'])\nprint('D candidate freeze SHA',dres['D_candidate_freeze_sha256'])"),
m('Actual standard GLTFLoader comparison in four new native shape/pose states; the near-tangent correction is subpixel.'),
c("display(Image(filename=str(DD/'actual-comparison-d.jpg')))"),
c("display(Image(filename=str(DD/'actual-native-held-chart.png')))"),
c("for scope,z0 in dres['summary'].items():\n print(scope)\n for k in 'CD':\n  q=z0[k]\n  print(k,'source-relative gates',q['pass_count'],'/',q['gate_count'],'mean RMS mm',q['mean_rms_mm'],'min area ratio',q['min_area_ratio'],'max new self',q['max_new_self'])\n  print(q['absolute_gates'])\n print('Target contact',z0['target_pair'])\nprint('Promotion',dres['promotion'])"),
m('No further candidate. Distinct source-relative diagnostic and original qualification results must not be conflated. Fitted actual underlayer evidence only, not arbitrary garments, gait capture, zero-contact continuous domain or art production.')
])
NotebookClient(nb,timeout=90,kernel_name='python3',resources={'metadata':{'path':str(R)}}).execute()
n.write(nb,D/'experiment-final.ipynb')
