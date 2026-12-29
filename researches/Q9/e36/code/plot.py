import pathlib,json,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
r=json.loads(pathlib.Path(sys.argv[1]).read_text());m=r['metrics'];colors=['#a9b0bc','#296c9b']
fig,axs=plt.subplots(2,2,figsize=(11,7.5),facecolor='#f8fafc')
def paired(ax,names,aa,bb,yl,title):
 x=np.arange(len(names));ww=.34;ax.bar(x-ww/2,aa,ww,color=colors[0],label='Global A');ax.bar(x+ww/2,bb,ww,color=colors[1],label='Owner B');ax.set_xticks(x,names);ax.set_ylabel(yl);ax.set_title(title,loc='left',fontsize=12,fontweight='semibold');ax.grid(axis='y',alpha=.22);ax.set_axisbelow(True);ax.spines[['right','top']].set_visible(False)
 for i,v in enumerate(aa):ax.text(i-ww/2,v+max(aa+bb)*.022,f'{v:.3f}',ha='center',fontsize=9)
 for i,v in enumerate(bb):ax.text(i+ww/2,v+max(aa+bb)*.022,f'{v:.3f}',ha='center',fontsize=9)
 ax.set_ylim(0,max(aa+bb)*1.23)
def vals(field):return [m[a][field] for a in ('A','B')]
paired(axs[0,0],['All held\n4,775','Near other owner\n1,323'],[m['A']['weights_full_L1']['mean'],m['A']['weights_risk_L1']['mean']],[m['B']['weights_full_L1']['mean'],m['B']['weights_risk_L1']['mean']],'Weight L1','Original native held weights')
paired(axs[0,1],['All held','Near other owner'],[m['A']['pooled_nonrest_pose_full_mm']['rms'],m['A']['pooled_nonrest_pose_risk_mm']['rms']],[m['B']['pooled_nonrest_pose_full_mm']['rms'],m['B']['pooled_nonrest_pose_risk_mm']['rms']],'RMS (mm)','Four native diagnostic joint poses')
paired(axs[1,0],['Risk p95','Risk max'],[m['A']['pooled_nonrest_pose_risk_mm']['p95'],m['A']['pooled_nonrest_pose_risk_mm']['max']],[m['B']['pooled_nonrest_pose_risk_mm']['p95'],m['B']['pooled_nonrest_pose_risk_mm']['max']],'Error (mm)','Residual tail: not uniformly correct')
ax=axs[1,1];counts=r['query_error_direction_counts'];keys=['improved','tie','worse'];cc=['#296c9b','#d5dae2','#ba775e'];tot=[4775,1323]
left=np.zeros(2)
for j,k in enumerate(keys):
 n=np.array([counts['full'][k],counts['risk'][k]])/tot*100;ax.barh([0,1],n,left=left,color=cc[j],label=k.capitalize())
 for i,v in enumerate(n):ax.text(left[i]+v/2,i,f'{v:.1f}%',ha='center',va='center',fontsize=10,color='white' if j!=1 else '#253346')
 left+=n
ax.set_yticks([0,1],['All held','Risk']);ax.invert_yaxis();ax.set_xlim(0,100);ax.set_xlabel('Share of queries');ax.set_title('Paired L1 direction — B versus A',loc='left',fontsize=12,fontweight='semibold');ax.spines[['right','top']].set_visible(False)
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=colors[0],label='Global KNN4'),Patch(color=colors[1],label='Known-owner KNN4'),Patch(color=cc[1],label='Tie'),Patch(color=cc[2],label='Worse (direction panel)')],loc='lower center',ncol=4,frameon=False,fontsize=10)
fig.suptitle('Known hair owner reduces transfer errors',x=.07,y=.98,ha='left',fontsize=21,fontweight='bold',color='#173046')
fig.text(.07,.925,'Actual native Bunny sample • one deterministic train / held split • four diagnostic poses, not authored motion',fontsize=10,color='#445568')
fig.tight_layout(rect=[.035,.065,.98,.9]);fig.savefig(sys.argv[2],dpi=170,bbox_inches='tight',facecolor=fig.get_facecolor())
