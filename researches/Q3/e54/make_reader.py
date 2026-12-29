from pathlib import Path
import nbformat as n,contextlib,io,base64
import matplotlib
matplotlib.use('Agg')
nb=n.v4.new_notebook(cells=[
n.v4.new_markdown_cell('# Q3/e54 — Native aspect-ratio parameter economy\nActual strict 5/8 reject, one constant ratio uses fewer editing values but has source-specific and tail/anchor costs. Known major chord oracle, actual held original complementary chord only.'),
n.v4.new_code_cell("""import json,numpy as np
r=json.load(open('result.json'));ag=r['aggregates'];q=json.load(open('qualification.json'))
print('Actual charts',r['actual_native_chart_count'],'held original minor chords',r['actual_withheld_minor_lengths'],'held axis swaps',r['actual_held_major_pair_swaps'])
for n,z in q['sources'].items():print(n,z['actual_qualifying_count'],'/',z['actual_chart_count'],'selected',z['selected_count'])
print(ag)
print('Strict',r['pass_count'],'/',len(r['gates']),r['gates'])
print(json.load(open('independent-readback.json')))"""),
n.v4.new_code_cell("""import matplotlib.pyplot as plt
fig,axs=plt.subplots(1,3,figsize=(12,4.6),layout='constrained')
x=np.arange(3);arms=('A','B');colors=['#587e9a','#c98759'];names=['Miry','Akari','Both']
for j,a in enumerate(arms):
 v=ag[a];b=axs[0].bar(x+(j-.5)*.32,[v['per_source_owner_macro_held_minor_RMS_mm']['Miry-romance-bunny'],v['per_source_owner_macro_held_minor_RMS_mm']['Akari-Kira'],v['native_owner_macro_held_minor_RMS_mm']],.3,color=colors[j],label=('PCHIP','Constant')[j]);axs[0].bar_label(b,fmt='%.3f',padding=2,fontsize=8)
axs[0].set_xticks(x,names);axs[0].set_ylim(0,.13);axs[0].set_ylabel('Actual held RMS (mm)');axs[0].set_title('Actual source-specific error');axs[0].legend(frameon=False,fontsize=8)
xx=np.arange(3)
for j,a in enumerate(arms):
 v=ag[a];b=axs[1].bar(xx+(j-.5)*.32,[v['pooled_held_minor_p95_mm'],v['pooled_held_minor_max_mm'],v['observed_anchor_max_mm']],.3,color=colors[j]);axs[1].bar_label(b,fmt='%.3f',padding=2)
axs[1].set_xticks(xx,['Held P95','Held max','Anchor max']);axs[1].set_ylim(0,.55);axs[1].set_ylabel('Absolute error (mm)');axs[1].set_title('Tail and measured anchor cost')
b=axs[2].bar(np.arange(2),[ag[a]['observed_ratio_controls_total']for a in arms],.52,color=colors);axs[2].bar_label(b,padding=3);axs[2].set_xticks(np.arange(2),['PCHIP','Constant']);axs[2].set_ylim(0,85);axs[2].set_ylabel('Ratio edit control values');axs[2].set_title('83% fewer controls')
for ax in axs:ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.18)
fig.suptitle('Q3/e54 | Constant aspect ratio has a source-specific cost',fontsize=14,fontweight='bold')
fig.savefig('actual-aspect-ratio-comparison.png',dpi=170,bbox_inches='tight');plt.show()"""),
n.v4.new_markdown_cell('Same original actual dense major chord, same six minor observations, and true original complementary chord as held target. Fixed strict rejection preserved; conditional parameter economy, not general physical thickness or art acceptance.')]);nb.metadata={'kernelspec':{'display_name':'Python 3','name':'python3','language':'python'},'execution_scope':'Actual source scalar reader only, no original source or candidate run.'};env={}
for i,c in enumerate([x for x in nb.cells if x.cell_type=='code'],1):
 b=io.StringIO()
 with contextlib.redirect_stdout(b):exec(c.source,env)
 c.execution_count=i;c.outputs=[]
 if b.getvalue():c.outputs.append(n.v4.new_output('stream',name='stdout',text=b.getvalue()))
 if 'fig.savefig' in c.source:c.outputs.append(n.v4.new_output('display_data',data={'image/png':base64.b64encode(Path('actual-aspect-ratio-comparison.png').read_bytes()).decode()},metadata={}))
n.validate(nb);n.write(nb,'experiment.ipynb')
