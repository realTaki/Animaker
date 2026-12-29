from pathlib import Path
import nbformat as n
import matplotlib
matplotlib.use('Agg')
import contextlib,io,base64
nb=n.v4.new_notebook(cells=[
n.v4.new_markdown_cell('# Q3/e52 — Native ring removal screening\nActual source qualification STOP before any matched candidate or held pose.'),
n.v4.new_code_cell("""import json
q=json.load(open('qualification-public.json'))
for k,v in q['sources'].items():
    print(k, 'charts',v['actual_chart_scope_count'],'qualified',v['actual_qualifying_charts'],'nearstraight+UV rows',v['all_nearstraight_UV_rows'],'dev risk',v['all_development_risk_rows'])
    print(' gates',v['actual_five_gates_pass_counts'])
print('A/B rankings',q['actual_candidate_ranks'],'held diagnostics',q['actual_held_diagnostic_reads'])
print('Exact deterministic source-only replay',json.load(open('replay-receipt.json'))['exact_replay'])"""),
n.v4.new_code_cell("""import numpy as np
import matplotlib.pyplot as plt
v=list(q['sources'].values());x=np.arange(2);names=['Miry romance','Bunny']
fig,axes=plt.subplots(1,2,figsize=(9,4.5),layout='constrained')
colors=['#198579','#7985ab']
a=axes[0].bar(x,[z['actual_qualifying_charts'] for z in v],.54,color=colors)
axes[0].bar_label(a,labels=[f"{z['actual_qualifying_charts']}/{z['actual_chart_scope_count']}"for z in v],padding=3)
axes[0].axhline(4,color='#af5454',ls='--',label='Require 4 qualified charts/file');axes[0].legend(frameon=False,fontsize=9)
axes[0].set_title('Five-gate native chart qualification')
axes[0].set_ylim(0,5.5)
a=axes[1].bar(x-.18,[z['all_nearstraight_UV_rows'] for z in v],.34,color='#538e9f',label='Nearstraight + original UV')
b=axes[1].bar(x+.18,[z['all_development_risk_rows'] for z in v],.34,color='#c78b61',label='Development risk')
axes[1].bar_label(a,padding=3);axes[1].bar_label(b,padding=3);axes[1].legend(frameon=False,fontsize=9)
axes[1].set_ylim(0,90);axes[1].set_title('Actual source eligible internal rows')
for ax in axes:
    ax.set_xticks(x,names);ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.16)
fig.suptitle('Q3/e52 | Source eligibility STOP',fontsize=14,fontweight='bold')
fig.savefig('actual-ring-screen-qualification.png',dpi=170,bbox_inches='tight')
plt.show()"""),
n.v4.new_markdown_cell('Actual source diagnostic motion is not an authored animation or dynamics test. There is no candidate, held evaluation, mesh change or comparative method verdict.')
]);nb.metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'execution_scope':'In-process actual scalar-only reader; no candidate/held run.'};env={}
for i,c in enumerate([c for c in nb.cells if c.cell_type=='code'],1):
 b=io.StringIO()
 with contextlib.redirect_stdout(b):exec(c.source,env)
 c.execution_count=i;c.outputs=[]
 if b.getvalue():c.outputs.append(n.v4.new_output('stream',name='stdout',text=b.getvalue()))
 if 'fig.savefig' in c.source:c.outputs.append(n.v4.new_output('display_data',data={'image/png':base64.b64encode(Path('actual-ring-screen-qualification.png').read_bytes()).decode()},metadata={}))
n.validate(nb);n.write(nb,'experiment.ipynb')
