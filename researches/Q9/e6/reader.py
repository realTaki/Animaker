from pathlib import Path
import nbformat as n
from nbclient import NotebookClient
D=Path(__file__).resolve().parent
m=n.v4.new_markdown_cell;c=n.v4.new_code_cell
nb=n.v4.new_notebook(cells=[
m('# Q9/e6 — Actual native fitted garment morph transfer\n\n**Strict reject, 5/7 each; 3/3 comparative.** Source is real CC0 Akane PC1.1, a fitted inner torso with authored body+garment Chest_L/Spine_L keys. Prior preflight could not qualify three role meshes. See README and frozen protocol.'),
c("import json\nfrom pathlib import Path\nfrom IPython.display import display,Image\nD=Path.cwd()\nr=json.loads((D/'result.json').read_text())\nfit=json.loads((D/'fit-receipt.json').read_text())\nq=json.loads((D/'source-qualification.json').read_text())\nprint(q['source_sha256'],q['body_V'],q['body_T'],q['garment_V'],q['garment_T'],q['native_rig_joints'])"),
m('## Actual observations and isolation\nThe original 3506T torso was fitted; two unsupported glove components excluded. Both arms know identical neutral garment, actual body endpoints and bind geometry; actual garment keys evaluator-only after A/B seal. Two full endpoint targets generate standard native additive morphs; five held shape combinations and three controlled native poses, not captured motion or independent authored garment fitting per combination.'),
c("print('Prereg SHA',r['prereg_sha256'])\nprint('A/B freeze SHA',r['candidate_freeze_sha256'])\nprint('Fit input',fit['fit_input_sha256'],'source garment keys exposed?',q['candidate_garment_keys_present'])\nprint('Actual binding gap percentiles mm',fit['actual_binding_gap_mm_percentiles'])\nprint('Exact openings',fit['exact_common_boundaries'])"),
m('## Actual matched native view\nPlain diagnostic colors, same real body and original garment UVs; no external texture assets. One actual stock GLTFLoader capture. Source navel crease retained. Differences are small.'),
c("display(Image(filename=str(D/'actual-comparison.jpg')))"),
m('## Gates and held native results'),
c("for k in 'AB':\n s=r['summary'][k]\n print(k,'held RMS',s['held_mean_rms_mm'],'mm | IoU',100*s['held_mean_iou'],'% | min area ratio',s['held_min_facet_area_ratio'],'| max new self pairs',s['max_new_self'])\n print(s['absolute_gates'])\n print('stock max CPU disagreement mm',r['stock_summary'][k]['stock_max_cpu_error_mm'])\nprint('B comparative',r['comparative'])\nprint('elapsed speed ratio A/B',fit['A_total_elapsed_s']/fit['B_total_elapsed_s'])"),
m('The source already has ten local self pairs. Both candidates’ totals no greater than source, but new pair identities and minimum posed facet ratio violate predeclared physical gates. No threshold changed. Useful conditional direction: fast fixed binding for a closely fitted underlayer, still require localized actual geometry/pose checks. No general claim about arbitrary clothing, no measured human author time.'),
c("d=json.loads((D/'failure-diagnosis.json').read_text())\nrow=next(x for x in d['rows'] if x['shape']=='mixed-full' and x['pose']=='bend')\nfor k in 'AB':\n print(k,'facet',row[k]['worst_facet_ID'],'source area mm²',row[k]['source_area_mm2'],'candidate area mm²',row[k]['candidate_area_mm2'])")
],metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'}})
NotebookClient(nb,timeout=90,kernel_name='python3',resources={'metadata':{'path':str(D)}}).execute()
n.write(nb,D/'experiment.ipynb')
