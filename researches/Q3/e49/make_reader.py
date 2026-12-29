import os,contextlib,io,base64
from pathlib import Path
import nbformat as n
import matplotlib
matplotlib.use('Agg')
D=Path(__file__).parent;os.chdir(D)
nb=n.v4.new_notebook(cells=[n.v4.new_markdown_cell("# Q3/e49 — Actual face-skin radial host source qualification\nActual native known geometry three distinct source files, fixed original dynamic-collider center as coordinate gauge only. Actor's spring collider is not a complete anatomical head. Source STOP, no sphere/ellipsoid prediction or held scoring."),
n.v4.new_code_cell("""import json,numpy as np
from pathlib import Path
q=json.loads(Path('qualification.json').read_text());s=json.loads(Path('source-context.json').read_text())
for k,v in q['sources'].items():
    print(k,v['actual_angular_cell_admission'],'source gates',v['qualification_gates'],'native face boundary edges',s['sources'][k]['boundary_edges'])
print('All source qualified',q['all_gates_pass'],'predictions',q['prediction_performed'])"""),
n.v4.new_code_cell("""import matplotlib.pyplot as plt
v=list(q['sources'].values());names=['Miry','Akari','Pee']
fig,ax=plt.subplots(figsize=(8.5,5),layout='constrained')
parts=['unique','missing','multiple'];colors=['#16847e','#c4c5d0','#bd7c51'];labels=['Unique measured positive hit','Missing native surface','Multiple positive hits']
x=np.arange(3);bottom=np.zeros(3)
for k,c,l in zip(parts,colors,labels):
    raw=[z['actual_angular_cell_admission']['held'][k]for z in v]
    a=np.array([100*r/z['actual_angular_cell_admission']['held']['cell_count']for r,z in zip(raw,v)])
    bars=ax.bar(x,a,.58,bottom=bottom,color=c,label=l,zorder=2)
    for j,(b,r,y)in enumerate(zip(bars,raw,a)):
        if y>4:ax.text(b.get_x()+b.get_width()/2,bottom[j]+y/2,f'{r}',ha='center',va='center',color='white'if k=='unique'else'#283042',fontweight='bold',fontsize=10)
    bottom+=a
ax.axhline(35,linestyle='--',color='#933a36',linewidth=1.5,label='Prelocked unique support ≥35%',zorder=3)
ax.set_ylim(0,105);ax.set_yticks(range(0,101,20),[f'{a}%'for a in range(0,101,20)]);ax.set_xticks(x,names);ax.set_title('Actual native face rays | source qualification STOP',fontsize=14,fontweight='bold')
ax.grid(axis='y',alpha=.17,zorder=0);ax.spines[['top','right']].set_visible(False);ax.legend(loc='upper center',bbox_to_anchor=(.5,-.1),ncol=2,frameon=False,fontsize=8.5)
fig.savefig('actual-head-support-qualification.png',dpi=165,bbox_inches='tight',facecolor='white');plt.show()"""),
n.v4.new_markdown_cell("All 3 exceed 24 actual unique training directions and rank/conditioning support but each lacks the preregistered held unique direction coverage35%. 528/738 actual held input directions find no native face surface; 8 multiple. Missing source geometry not inferred. No A/B or physical collision verdict.")])
nb.metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'execution_scope':'Direct in-process scalar reader; no prediction or source re-estimation.'};env={};num=0
for c in nb.cells:
    if c.cell_type!='code':continue
    num+=1;buf=io.StringIO()
    with contextlib.redirect_stdout(buf):exec(c.source,env)
    c.execution_count=num;c.outputs=[]
    if buf.getvalue():c.outputs.append(n.v4.new_output('stream',name='stdout',text=buf.getvalue()))
    if 'fig.savefig' in c.source:c.outputs.append(n.v4.new_output('display_data',data={'image/png':base64.b64encode(Path('actual-head-support-qualification.png').read_bytes()).decode()},metadata={}))
n.validate(nb);n.write(nb,'experiment.ipynb')
