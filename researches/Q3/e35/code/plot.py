from pathlib import Path
import sys,json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
r=json.loads(Path(sys.argv[1]).read_text());m=r['pooled_group_metrics'];fig,axs=plt.subplots(2,2,figsize=(12.0,7.4),facecolor='#f8fafc');C=['#4f749b','#ce9274']
def bars(ax,names,a,b,y,title):
 x=np.arange(len(names));w=.32;ax.bar(x-w/2,a,w,color=C[0],label='Mask A');ax.bar(x+w/2,b,w,color=C[1],label='Pigment B');ax.set_xticks(x,names);ax.set_ylabel(y);ax.set_title(title,loc='left',fontsize=12,weight='semibold');ax.set_ylim(0,max(a+b)*1.2)
 for i,v in enumerate(a):ax.text(i-w/2,v+max(a+b)*.025,f'{v:.1f}',ha='center',fontsize=9)
 for i,v in enumerate(b):ax.text(i+w/2,v+max(a+b)*.025,f'{v:.1f}',ha='center',fontsize=9)
 ax.grid(axis='y',alpha=.22);ax.set_axisbelow(True);ax.spines[['right','top']].set_visible(False)
a=m['matched']['A'];b=m['matched']['B'];bars(axs[0,0],['Mean','Median','P90'],[a['mean_deg'],a['median_deg'],a['p90_deg']],[b['mean_deg'],b['median_deg'],b['p90_deg']],'Angular error (deg)','15,028 matched native-truth pixels')
bars(axs[0,1],['Within 15°','Valid coverage'],[100*a['within15_fraction'],100*r['A_valid_truth_coverage']],[100*b['within15_fraction'],100*r['B_valid_truth_coverage']],'Percent','Comparable accuracy and practical coverage')
ax=axs[1,0];views=r['per_view'];x=np.arange(len(views));ya=[v['groups']['matched']['A']['mean_deg']if v['matched_px'] else np.nan for v in views];yb=[v['groups']['matched']['B']['mean_deg']if v['matched_px'] else np.nan for v in views];ax.plot(x,ya,'o-',color=C[0]);ax.plot(x,yb,'o-',color=C[1]);ax.set_xticks(x,[f'{v["yaw_pitch"][0]}°\n{v["matched_px"]:,}'for v in views],fontsize=8);ax.set_xlabel('Held yaw / matched pixels');ax.set_ylabel('Mean angular error (deg)');ax.set_title('View effects (macro is unweighted)',loc='left',fontsize=12,weight='semibold');ax.grid(alpha=.22);ax.spines[['right','top']].set_visible(False);ax.text(4,16,'no source support',ha='center',fontsize=9,color='#6b7180')
bars(axs[1,1],['Brightest 25%\nby observed L','Other L'],[m[k]['A']['mean_deg']for k in ['bright_top25','other_luminance']],[m[k]['B']['mean_deg']for k in ['bright_top25','other_luminance']],'Mean angle (deg)','Brightness stratum — descriptive')
fig.suptitle('Actual native UV-direction proxy: pigment alone fails',x=.065,y=.98,ha='left',fontsize=20,weight='bold',color='#173348')
fig.text(.065,.928,'One prequalified native hair owner • eight held views • exact observed source RGB/mask replay • 2/5 outcome gates',fontsize=10,color='#4d6471')
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=C[0],label='A · mask distance-field tangent'),Patch(color=C[1],label='B · RGB structure-tensor tangent')],loc='lower center',ncol=2,frameon=False)
fig.tight_layout(rect=[.035,.065,.98,.88]);fig.savefig(sys.argv[2],dpi=170,bbox_inches='tight',facecolor=fig.get_facecolor())
