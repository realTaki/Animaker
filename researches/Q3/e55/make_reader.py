from pathlib import Path
import nbformat as n,contextlib,io,base64
import matplotlib
matplotlib.use('Agg')
nb=n.v4.new_notebook(cells=[
n.v4.new_markdown_cell('# Q3/e55 — Exact source geometry cross-section measurement\nActual original 8 ordinary hair pieces/56 known PCA-axis planes. Strict 6/6, one simple contour and zero holes each, no reconstructed shape or art inference.'),
n.v4.new_code_cell("""import json,numpy as np
r=json.load(open('result.json'));q=json.load(open('qualification.json'));ag=r['aggregates']
print(r['actual_fixed_source_owners'],r['actual_fixed_source_planes'],'actual source sections',r['pass_count'],'/',len(r['gates']))
for a,z in ag.items():
 print(a,z['all'])
 print('per source',z['per_source'])
print(r['gates'])
print('Independent',json.load(open('independent-readback.json')))"""),
n.v4.new_code_cell("""import matplotlib.pyplot as plt
fig,axs=plt.subplots(1,2,figsize=(10,4.8),layout='constrained')
x=np.arange(3);metrics=('width_axis_relative_MAE_mean','perimeter_relative_abs_error_mean','area_relative_abs_error_mean');cols=['#4f8597','#c9845b','#7d91b4']
for j,(title,d)in enumerate([('Akane',ag['A']['per_source']['Akane']),('Carlotta',ag['A']['per_source']['Carlotta']),('Both',ag['A']['all'])]):
 b=axs[0].bar(x+(j-1)*.25,[100*d[k] for k in metrics],.23,color=cols[j],label=title);axs[0].bar_label(b,fmt='%.1f%%',padding=2,fontsize=8)
axs[0].axhline(0,color='#258566',ls='--',label='B exact edge (~0)');axs[0].set_xticks(x,['Width','Perimeter','Area']);axs[0].set_ylim(0,225);axs[0].set_ylabel('Mean relative error (%)');axs[0].set_title('Actual nearest-12 hull error');axs[0].legend(frameon=False,fontsize=8)
b=axs[1].bar(np.arange(2),[1000*ag[a]['all']['measurement_CPU_seconds'] for a in ('A','B')],.52,color=['#c9845b','#258566']);axs[1].bar_label(b,fmt='%.1f',padding=3);axs[1].set_xticks(np.arange(2),['Nearest-12','Exact edges']);axs[1].set_ylabel('Actual CPU (ms, all 56 planes)');axs[1].set_title('Exactness has a small CPU cost');axs[1].set_ylim(0,120)
for ax in axs:ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.17)
fig.suptitle('Q3/e55 | Exact original triangle-plane section measurement',fontsize=14,fontweight='bold')
fig.savefig('actual-native-section-measurement.png',dpi=170,bbox_inches='tight');plt.show()"""),
n.v4.new_markdown_cell('Exact actual known source meshes, source-defined section planes, no mesh modification or reconstruction. All 56 source sections are single simple loops with zero holes; no arbitrary contour/mesh or art claim.')]);nb.metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'execution_scope':'In-process actual source scalar-only reader, no source geometry or candidate calculation.'};env={}
for i,c in enumerate([x for x in nb.cells if x.cell_type=='code'],1):
 b=io.StringIO()
 with contextlib.redirect_stdout(b):exec(c.source,env)
 c.execution_count=i;c.outputs=[]
 if b.getvalue():c.outputs.append(n.v4.new_output('stream',name='stdout',text=b.getvalue()))
 if 'fig.savefig'in c.source:c.outputs.append(n.v4.new_output('display_data',data={'image/png':base64.b64encode(Path('actual-native-section-measurement.png').read_bytes()).decode()},metadata={}))
n.validate(nb);n.write(nb,'experiment.ipynb')
