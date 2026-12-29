import os,contextlib,io,base64
from pathlib import Path
import nbformat as n
import matplotlib
matplotlib.use('Agg');D=Path(__file__).parent;os.chdir(D)
nb=n.v4.new_notebook(cells=[n.v4.new_markdown_cell("# Q3/e51 — Actual conditional Miry rail-weight functions\nThree geometry+donor-qualified original Miry charts from independently preserved e50 STOP. Same 24 original donor W rows per chart, A6 shared vectors vs B24 rail vectors. Native rig source diagnostic turns only. Actual held source W and opaque context/strict physical checks. No production art or dynamic claim."),
n.v4.new_code_cell("""from pathlib import Path
import json,numpy as np
r=json.loads(Path('result.json').read_text());print('Strict',sum(r['gates_prelocked']),'/7')
print('Actual source held motion RMS',r['true_actual_held_motion_macro_RMS_mm'],'true W variation',r['true_actual_source_longitudinal_variation_macro_L1'])
print('Actual macro',r['equal_owner_macro'])
for z in r['actual_chart_rows']:
    print(z['chart_label'],'T',z['actual_T'],'held',z['held_points'],'W A/B',*[z['arms'][a]['held_W_L1']['mean']for a in 'AB'])
    for p in z['poses']:print(p['pose'],'held P RMS A/B',*[p['arms'][a]['held_actual_native_position_error_mm']['RMS']for a in 'AB'],'novel',*[p['arms'][a]['novel_vs_actual_source_raw_pair_ids']for a in 'AB'])
print('Independent',json.loads(Path('independent-aggregate.json').read_text()))"""),
n.v4.new_code_cell("""import matplotlib.pyplot as plt
m=r['equal_owner_macro'];v=[m[k]for k in 'AB'];fig,axs=plt.subplots(1,4,figsize=(13.4,4.6),layout='constrained')
for ax,(k,title,fmt)in zip(axs,[('held_W_L1_equal_owner_mean','Actual held W L1','.4f'),('actual_held_P_RMS_equal_pose_owner_mm','Actual diagnostic held P RMS (mm)','.3f'),('novel_strict_raw_pair_occurrences','New strict pair occurrences','d'),('opaque_visible_IoU_mean','Actual opaque owner IoU','.4f')]):
    a=[z[k]for z in v];bars=ax.bar([0,1],a,.56,color=['#7856a2','#16847e'])
    ax.bar_label(bars,labels=[format(t,fmt)for t in a],padding=3);ax.set_xticks([0,1],['A shared','B rails']);ax.set_title(title,fontsize=10);ax.set_ylim(0,max(a)*1.23);ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15)
fig.suptitle('Actual original Miry known weight donors | strict 3/7 reject, native pose and visibility regress',fontsize=13,fontweight='bold')
fig.savefig('actual-miry-rail-weight-chart.png',dpi=170,bbox_inches='tight',facecolor='white');plt.show()"""),
n.v4.new_markdown_cell("Actual held W slightly improves, actual posed points and visible-owner agreement worsen. Strong physical source-related residual contact remains in both. Source donor eligible but insufficient actual measured sparse longitudinal information for blanket per-rail preference. Single known source conditional negative; no skin/mesh/artist generalization.")]);nb.metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'execution_scope':'Direct actual scalar reader in-process; source geometry/weight arrays private, no candidate/source re-estimation.'}
env={};num=0
for c in nb.cells:
    if c.cell_type!='code':continue
    num+=1;b=io.StringIO()
    with contextlib.redirect_stdout(b):exec(c.source,env)
    c.execution_count=num;c.outputs=[]
    if b.getvalue():c.outputs.append(n.v4.new_output('stream',name='stdout',text=b.getvalue()))
    if 'fig.savefig'in c.source:c.outputs.append(n.v4.new_output('display_data',data={'image/png':base64.b64encode(Path('actual-miry-rail-weight-chart.png').read_bytes()).decode()},metadata={}))
n.validate(nb);n.write(nb,'experiment.ipynb')
