from pathlib import Path
import nbformat as n,contextlib,io,base64
import matplotlib
matplotlib.use('Agg')
nb=n.v4.new_notebook(cells=[
n.v4.new_markdown_cell('# Q9/e92 — Same actual surface, different strict face-pair counts\nActual source-selected positive original hair-owner contacts, exact midpoint retessellation only. Strict 7/7 tested scope; contact counts depend on tessellation; parent interval coverage is not physical severity.'),
n.v4.new_code_cell("""import json,numpy as np
r=json.load(open('result.json'));q=json.load(open('qualification-public.json'))
print('Original baseline strict pairs',sum(x['actual_source_parent_strict_pairs']for x in r['blocks']),'child strict',sum(x['actual_positive_child_strict_pairs']for x in r['blocks']))
print('Original parent labels retained',sum(x['actual_original_parent_labels_covered']for x in r['blocks']),'novel',sum(x['actual_novel_parent_labels']for x in r['blocks']))
for x in r['blocks']:
 print(x['block'],x['actual_source_parent_strict_pairs'],x['actual_positive_child_strict_pairs'],x['actual_original_parent_strict_union_coverage_fraction'],x['actual_original_parent_inclusive_union_coverage_fraction'],x['actual_max_original_parent_strict_missing_mm'])
print('Strict',r['pass_count'],'/',len(r['gates']),r['gates'])
print('Original completed computation, serializer-only recovery',json.load(open('serialization-recovery-receipt.json'))['checks'])"""),
n.v4.new_code_cell("""import matplotlib.pyplot as plt
fig,axs=plt.subplots(1,2,figsize=(10,4.7),layout='constrained')
v=r['blocks'];x=np.arange(len(v));names=['Willow rest','Willow 1.375s','Akane rest']
for j,(title,key,c) in enumerate([('Original','actual_source_parent_strict_pairs','#4c8496'),('Retessellated','actual_positive_child_strict_pairs','#c78157')]):
 b=axs[0].bar(x+(j-.5)*.35,[z[key]for z in v],.33,color=c,label=title);axs[0].bar_label(b,padding=2,fontsize=8)
axs[0].set_xticks(x,names);axs[0].set_ylim(0,1250);axs[0].set_ylabel('Actual canonical strict pairs');axs[0].set_title('Count changes on same surface');axs[0].legend(frameon=False,fontsize=9)
for j,(title,k,c) in enumerate([('Raw child segment sum','actual_all_child_raw_segment_length_mm','#c78157'),('Strict parent interval union','actual_strict_parent_interval_union_length_mm','#369177'),('Inclusive parent interval union','actual_inclusive_parent_interval_union_length_mm','#6d8eaf')]):
 axs[1].plot(x,[100*z[k]/z['original_segment_length_raw_sum_mm'] for z in v],marker='o',ls=['-','--',':'][j],color=c,label=title)
axs[1].axhline(100,color='#8f989b',lw=.8);axs[1].set_xticks(x,names);axs[1].set_ylim(99.8,100.2);axs[1].set_ylabel('% of actual original parent length');axs[1].set_title('Length and parent coverage preserved');axs[1].legend(frameon=False,fontsize=8,loc='lower left')
for ax in axs:ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.18)
fig.suptitle('Q9/e92 | Same planar source surface, +44–50% strict pairs',fontsize=14,fontweight='bold')
fig.savefig('actual-retessellation-contact-comparison.png',dpi=170,bbox_inches='tight');plt.show()"""),
n.v4.new_markdown_cell('Source geometric parent intervals remain conserved in these selected actual cases; do not generalize to arbitrary topology, coplanar/tangency/visibility or physical severity. No native source model edit or export; same posed geometric surface only.')]);nb.metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'execution_scope':'In-process original recovered actual scalar reader only, no subdivision or predicate.'};env={}
for i,c in enumerate([x for x in nb.cells if x.cell_type=='code'],1):
 b=io.StringIO()
 with contextlib.redirect_stdout(b):exec(c.source,env)
 c.execution_count=i;c.outputs=[]
 if b.getvalue():c.outputs.append(n.v4.new_output('stream',name='stdout',text=b.getvalue()))
 if 'fig.savefig'in c.source:c.outputs.append(n.v4.new_output('display_data',data={'image/png':base64.b64encode(Path('actual-retessellation-contact-comparison.png').read_bytes()).decode()},metadata={}))
n.validate(nb);n.write(nb,'experiment.ipynb')
