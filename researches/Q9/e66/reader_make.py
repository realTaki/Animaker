from pathlib import Path
import nbformat as n
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
D=Path(__file__).resolve().parent
md=n.v4.new_markdown_cell;co=n.v4.new_code_cell
nb=n.v4.new_notebook(cells=[
md('# Q9/e66 — Existing native forearm twist helper\n**5/7 strict reject.** Actual CC0 SiroinoSotai PC source native geometry and previous actual mapped Pilot Guard diagnostic. Not ideal motion, authored Siroino clip, motion capture, DQS or source compression. Same original native geometry, weights, rig, all original animations; B alone appends one native rotation track on existing leaf.'),
co("import json\nfrom pathlib import Path\nfrom IPython.display import display, Image\nD=Path('.')\nR=json.loads((D/'RESULT.json').read_text()); Q=json.loads((D/'source-qualification.json').read_text()); E=json.loads((D/'evaluation.json').read_text())\nprint(R['status'],R['passed_count'],'/',R['total_gate_count']); print(Q['actual_native_source']); print(Q['source_native_axis'])"),
md('## Actual source qualification and held material support\nFive true closed native transverse loops, positive original helper influence. Seven source development phases, fixed six held material frames, repeated author motion values not independent clips. Source already has physical defects; no volume collapse claim.'),
co("print('actual source sections',[(k,v.get('area_mm2'),v.get('source_helper_support_mean')) for k,v in Q['rings'].items()]); print('held phases',Q['held_phases_not_run']); print('strong max roll gradients',R['strong_mean_max_material_roll_gradient_deg_per_normalized_forearm']); print('compare actual exact whole-body proper IDs',R['actual_held_proper_totals'], 'new occurrences',R['actual_novel_proper_pair_occurrences'])"),
co("display(Image(filename=str(D/'actual-stock-board.jpg'))); display(Image(filename=str(D/'actual-metric-chart.png')))"),
md('## Preserved source-relative rejection\nMaterial roll gradient improved 38.91% and affected edge strain modestly improved. But five local near-wrist facets newly violate the source ratio .25, and one exact actual elbow-side proper pair recurs at three high-twist poses. Fewer crossings in total is NOT zero novel crossings. This does not justify an unqualified fixed half-twist helper.'),
co("print(json.dumps(R['strict_gates'],indent=2)); print('same novel pair',R['actual_novel_pair_unique']); print('half rotation native interpolation max deg',R['actual_native_half_twist_max_interpolation_angle_deg']); print('ordinary native live world max mm',R['actual_native_stock_max_world_mm']); print(json.loads((D/'reporting-receipt.json').read_text()))"),
md('See protocol.md, README.md and the executed source and original/replay receipts. Private authentic native source/motion and candidate binary assets remain outside this archive. No new technique fitted after held scoring.')],metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
s=InteractiveShell.instance(); k=0
for cell in nb.cells:
    if cell.cell_type!='code':continue
    k+=1;cell.execution_count=k
    with capture_output() as cap:r=s.run_cell(cell.source,store_history=False)
    assert r.success,r.error_in_exec
    if cap.stdout:cell.outputs.append(n.v4.new_output('stream',name='stdout',text=cap.stdout))
    if cap.stderr:cell.outputs.append(n.v4.new_output('stream',name='stderr',text=cap.stderr))
    for o in cap.outputs:cell.outputs.append(n.v4.new_output('display_data',data=o.data,metadata=o.metadata))
n.validate(nb);n.write(nb,D/'experiment.ipynb');print('Executed reader cells',k)
