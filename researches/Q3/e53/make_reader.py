from pathlib import Path
import nbformat as n,contextlib,io,base64
import matplotlib
matplotlib.use('Agg')
nb=n.v4.new_notebook(cells=[
n.v4.new_markdown_cell('# Q3/e53 — Native guide interpolation: axis re-expression and true held accuracy\nActual 12 native source four-rail charts, 72 measured centroids, 413 native held unique. Strict 8/9 reject with mathematical equivariance independently positive. Guide-only, no exterior/image/art claim.'),
n.v4.new_code_cell("""import json,numpy as np
r=json.load(open('result.json'));q=json.load(open('qualification.json'));ag=r['aggregates']
print('Actual source charts',r['actual_native_owner_count'],'true withheld',r['actual_withheld_centroids'],'same source frames',r['same_guide_frames'])
for k,v in q['sources'].items():print(k,v['qualified_count'],'/',v['actual_chart_cue_count'],'actual observed qualify, fixed',v['selected_count'])
print(ag)
print('Strict',r['pass_count'],'/',len(r['gates']),r['gates'])
print('Independent true native checks',json.load(open('independent-readback.json')))"""),
n.v4.new_code_cell("""import matplotlib.pyplot as plt
fig,axs=plt.subplots(1,3,figsize=(12,4.8),layout='constrained')
colors=['#b78059','#238574'];x=np.arange(2);arms=('A','B')
for j,a in enumerate(arms):
 v=ag[a];b=axs[0].bar(x+(j-.5)*.33,[v['macro_native_RMS_mm'],v['macro_all_frame_RMS_mm']],.31,color=colors[j],label=('PCHIP','Vector spline')[j]);axs[0].bar_label(b,fmt='%.2f',padding=2)
axs[0].set_xticks(x,['Native','All frames']);axs[0].set_ylim(0,4.5);axs[0].set_ylabel('Actual held RMS (mm)');axs[0].set_title('True held guide accuracy' + chr(10) + '8.32% gain < locked 10%');axs[0].legend(frameon=False,fontsize=8)
b=axs[1].bar(x,[ag[a]['macro_frame_reexpression_RMS_mm']for a in arms],.55,color=colors);axs[1].bar_label(b,labels=['1.711','~0'],padding=3);axs[1].set_ylim(0,2);axs[1].set_xticks(x,['PCHIP','Vector']);axs[1].set_ylabel('Self mismatch RMS (mm)');axs[1].set_title('Same geometry, rotated axes' + chr(10) + '(not true accuracy)')
b=axs[2].bar(x,[ag[a]['macro_sampled_arc_error_pct']for a in arms],.55,color=colors);axs[2].bar_label(b,fmt='%.3f%%',padding=3);axs[2].set_ylim(0,2.3);axs[2].set_xticks(x,['PCHIP','Vector']);axs[2].set_ylabel('Absolute sampled arc error (%)');axs[2].set_title('Actual arc tradeoff')
for ax in axs:ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.17)
fig.suptitle('Q3/e53 | Rotation invariance ≠ held accuracy',fontsize=14,fontweight='bold')
fig.savefig('actual-vector-guide-comparison.png',dpi=170,bbox_inches='tight');plt.show()"""),
n.v4.new_markdown_cell('Strong observed axis-consistency benefit and relative held error reduction, but preregistered minimum gain not reached. The native sampled-arc error worsens slightly. No post-held choice or retuning.')]);nb.metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'execution_scope':'In-process actual source scalar reader only, no new interpolation, source access or held computation.'};env={}
for i,c in enumerate([c for c in nb.cells if c.cell_type=='code'],1):
 b=io.StringIO()
 with contextlib.redirect_stdout(b):exec(c.source,env)
 c.execution_count=i;c.outputs=[]
 if b.getvalue():c.outputs.append(n.v4.new_output('stream',name='stdout',text=b.getvalue()))
 if 'fig.savefig'in c.source:c.outputs.append(n.v4.new_output('display_data',data={'image/png':base64.b64encode(Path('actual-vector-guide-comparison.png').read_bytes()).decode()},metadata={}))
n.validate(nb);n.write(nb,'experiment.ipynb')
