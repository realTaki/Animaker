from pathlib import Path
import nbformat as n
D=Path(__file__).resolve().parent
nb=n.v4.new_notebook()
nb.cells=[
n.v4.new_markdown_cell("# Q3/e48 — Existing dynamic root-chain assignment\nKnown measured native 3D centroid guides and same existing original rig only. No author weight data decoded before both A/B forecasts froze. Source author weights evaluator-only. Native dynamic group is not an artist lock. Restricted source scalar evidence only."),
n.v4.new_code_cell("""import json, numpy as np, matplotlib.pyplot as plt
from pathlib import Path
r=json.loads(Path('result.json').read_text())
q=json.loads(Path('qualification.json').read_text())
print('Source-only qual',sum(q['gates']),'/',len(q['gates']))
print('Prelocked strict',sum(r['gates_prelocked']),'/',len(r['gates_prelocked']))
print('Actual source chart totals',[(k,v['total'])for k,v in r['sources'].items()])
print('Prediction freeze',r['prediction_freeze_sha256'])
for k,v in list(r['sources'].items())+[('Total',r['aggregate'])]:
    print(k,'actual eligible',v['author_eligible'],'nonlabel',v['author_nonlabel'],
          'common-decisive',v['common_decisive_author_eligible'],
          'A/B correct',v['A']['common_decisive_correct'],v['B']['common_decisive_correct'],
          'risk correct',v['A']['risk_correct'],v['B']['risk_correct'],'/',v['risk_author_eligible'],
          'ineligible confident',v['A']['nonlabel_confident'],v['B']['nonlabel_confident'])
print('Independent',json.loads(Path('independent-aggregate.json').read_text()))"""),
n.v4.new_code_cell("""items=list(r['sources'].values())+[r['aggregate']]
names=['Miry','Miku','Kimi','Pooled']
fig,axs=plt.subplots(1,3,figsize=(15.3,4.7),layout='constrained',sharey=True)
x=np.arange(4);width=.32
spec=[('Correct on label-qualified, common-decisive','common_decisive_correct','common_decisive_author_eligible'),
      ('Correct on label-qualified disagreements','risk_correct','risk_author_eligible'),
      ('Confident forced choice on ineligible charts','nonlabel_confident','author_nonlabel')]
for ax,(title,key,den)in zip(axs,spec):
    for j,(method,label,color)in enumerate([('A','A · root point','#7352a4'),('B','B · finite chain','#147c84')]):
        n=[v[method][key] for v in items];d=[v[den] for v in items];vals=[100*aa/bb if bb else 0 for aa,bb in zip(n,d)]
        bars=ax.bar(x+(j-.5)*.40,vals,width,label=label,color=color,zorder=3)
        ax.bar_label(bars,labels=[f'{a}/{b}' for a,b in zip(n,d)],fontsize=8,padding=3)
    ax.set_title(title,fontsize=11);ax.set_xticks(x,names);ax.set_ylim(0,114);ax.set_yticks(np.arange(0,101,20),[f'{v}%' for v in range(0,101,20)]);ax.grid(axis='y',alpha=.18,zorder=0)
    ax.spines[['top','right']].set_visible(False)
axs[0].legend(loc='upper left',frameon=False,fontsize=9)
fig.suptitle('Actual native hair guides to existing rig roots | conditional 6/6, not automatic assignment',fontsize=14,fontweight='bold')
fig.savefig('actual-root-chain-chart.png',dpi=170,bbox_inches='tight',facecolor='white')
plt.show()"""),
n.v4.new_markdown_cell("The 20 actual eligible disagreements favor finite-chain B in aggregate (35%→55%), but Kimi reverses all seven. The right panel is a failure burden, not a gain: margin-based confidence is high even for 69 true author-ineligible groups. A 6/6 prereg comparison result does not accept either as an automatic root assignment method. Root IDs are local to each source, not comparable artist identities. Actual source and derived coordinates/geometry/imagery are not present.") ]
nb.metadata.kernelspec={'display_name':'Python 3','language':'python','name':'python3'}
import os,io,contextlib,base64
os.chdir(D)
nb.metadata.execution_scope='Actual scalar reader directly executed in process; zero candidate/source re-estimation; notebook display saved measured scalar chart only.'
env={};count=0
for c in nb.cells:
    if c.cell_type!='code':continue
    count+=1;buf=io.StringIO()
    with contextlib.redirect_stdout(buf):exec(c.source,env)
    c.execution_count=count;c.outputs=[]
    if buf.getvalue():c.outputs.append(n.v4.new_output('stream',name='stdout',text=buf.getvalue()))
    if 'fig.savefig' in c.source:c.outputs.append(n.v4.new_output('display_data',data={'image/png':base64.b64encode(Path('actual-root-chain-chart.png').read_bytes()).decode()},metadata={}))
n.validate(nb);n.write(nb,D/'experiment.ipynb')
