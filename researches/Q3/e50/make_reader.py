import os,contextlib,io,base64
from pathlib import Path
import nbformat as n
import matplotlib
matplotlib.use('Agg');D=Path(__file__).parent;os.chdir(D)
nb=n.v4.new_notebook(cells=[n.v4.new_markdown_cell("# Q3/e50 — Actual native sparse donor rail-weight eligibility\nBoth-source STOP before actual A/B candidate, original known rig only, native diagnostic joint turns (not author animation). Same fixed six donor ring stations and real author W samples. No held source W or pose read."),
n.v4.new_code_cell("""import json,numpy as np
from pathlib import Path
q=json.loads(Path('donor-qualification.json').read_text())
for n,v in q['sources'].items():
    print(n,'source qual',v['qualified_count'],'/',v['source_preselected'])
    print('  Cross-rail variation station counts',[sum(a>=.10 for a in r['actual_donor_cross_rail_max_pair_L1_per_station'])for r in v['rows']])
    print('  Actual native donor RMS diagnostic',[max(x['donor_RMS_mm']for x in r['actual_native_diagnostic_donor_motion'])for r in v['rows']])
print('all sources pass',q['all_sources_pass'])
print('Independent',json.loads(Path('independent-donor.json').read_text()))"""),
n.v4.new_code_cell("""import matplotlib.pyplot as plt
fig,axs=plt.subplots(1,2,figsize=(10,4.7),layout='constrained')
names=['Miry','Akari'];v=list(q['sources'].values());x=np.arange(2)
a=axs[0].bar(x,[t['qualified_count']for t in v],.55,color=['#16847e','#c2c5cc']);axs[0].bar_label(a,labels=[f'{t["qualified_count"]}/6'for t in v],padding=3);axs[0].axhline(3,ls='--',c='#9b4f4e',label='Require ≥3 charts');axs[0].legend(frameon=False);axs[0].set_xticks(x,names);axs[0].set_ylim(0,7);axs[0].set_title('Actual donor-qualified native charts')
for j,(z,c,l)in enumerate(zip(v,['#16847e','#8a72ad'],names)):
    a=[sum(t>=.10 for t in r['actual_donor_cross_rail_max_pair_L1_per_station'])for r in z['rows']];axs[1].bar(np.arange(6)+(j-.5)*.36,a,.32,color=c,label=l)
axs[1].axhline(2,ls='--',c='#9b4f4e',label='Require ≥2 observed stations');axs[1].set_xticks(np.arange(6),[f'Rank {i}'for i in range(1,7)]);axs[1].set_ylim(0,5);axs[1].legend(frameon=False,fontsize=8);axs[1].set_title('Actual stations with cross-rail W L1≥.10')
for ax in axs:ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.16)
fig.suptitle('Original two-source donor qualification STOP | no held source or A/B',fontsize=13,fontweight='bold')
fig.savefig('actual-rail-donor-qualification.png',dpi=165,bbox_inches='tight');plt.show()"""),
n.v4.new_markdown_cell("Miry actual 3/6 meet qualification; Akari 0/6 meet sampled cross-rail difference requirement. The developer dense-row census is not proof of sparse observed donor information in a fresh source. All original source gates and failures preserved; no interpolation candidate or held performance verdict.")]);nb.metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'execution_scope':'In-process scalar original source eligibility reader only.'};env={};num=0
for c in nb.cells:
    if c.cell_type!='code':continue
    num+=1;b=io.StringIO()
    with contextlib.redirect_stdout(b):exec(c.source,env)
    c.execution_count=num;c.outputs=[]
    if b.getvalue():c.outputs.append(n.v4.new_output('stream',name='stdout',text=b.getvalue()))
    if 'fig.savefig'in c.source:c.outputs.append(n.v4.new_output('display_data',data={'image/png':base64.b64encode(Path('actual-rail-donor-qualification.png').read_bytes()).decode()},metadata={}))
n.validate(nb);n.write(nb,'experiment.ipynb')
