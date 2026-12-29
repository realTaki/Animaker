import json,sys,numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
r=json.loads(Path(sys.argv[1]).read_text());fig,axs=plt.subplots(1,2,figsize=(11,4.5),facecolor='#f8fafc')
a=axs[0];labels=['Point root','Intermediate','Flared root'];cnt=[sum(z['root_class_observed']==x for z in r['targets'])for x in ['point','intermediate','flared']];a.bar(labels,cnt,color=['#467da1','#9fabb8','#c58b70']);a.set_ylim(0,8.2);a.set_ylabel('Actual target pieces');a.set_title('Frozen scope needs both point and flared',loc='left',weight='bold')
for i,z in enumerate(cnt):a.text(i,z+.15,str(z),ha='center',fontsize=12)
b=axs[1];x=np.arange(8);ww=[z['observed_max_width_mm']for z in r['targets']];b.bar(x,ww,color=['#b76c62'if w<4 else'#467da1'for w in ww]);b.axhline(4,color='#b76c62',lw=1.4,ls='--',label='Observed max ≥4 mm');b.set_xticks(x,[('Mi'if z['source']=='Miry-imagine-anime'else'Mk')+str(z['owner'])for z in r['targets']],fontsize=9);b.set_ylabel('Maximum of six observed widths (mm)');b.set_title('One observed width below locked range',loc='left',weight='bold');b.text(1,ww[1]+2,'3.646',ha='center',fontsize=10,color='#9b4b45');b.legend(frameon=False,fontsize=9,loc='upper right')
for ax in axs:ax.spines[['right','top']].set_visible(False);ax.grid(axis='y',alpha=.22);ax.set_axisbelow(True)
fig.suptitle('Adaptive width assay: actual source-scope STOP',x=.065,y=.98,ha='left',fontsize=20,weight='bold',color='#173348')
fig.text(.065,.9,'Two fresh real native sources • six original width observations each • withheld rows untouched • 4/6 gates',fontsize=10,color='#536779')
fig.tight_layout(rect=[.035,.02,.98,.845]);fig.savefig(sys.argv[2],dpi=170,bbox_inches='tight',facecolor=fig.get_facecolor())
