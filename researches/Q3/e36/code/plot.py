from pathlib import Path
import json,sys,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
r=json.loads(Path(sys.argv[1]).read_text());m=r['metrics'];C=['#386e9b','#c88769'];fig,axs=plt.subplots(2,2,figsize=(11.5,7.3),facecolor='#f8fafc')
def bars(ax,labels,a,b,title,y):
 x=np.arange(len(labels));w=.34;ax.bar(x-w/2,a,w,color=C[0]);ax.bar(x+w/2,b,w,color=C[1]);ax.set_xticks(x,labels);ax.set_ylabel(y);ax.set_title(title,loc='left',fontsize=12,weight='bold')
 for i,v in enumerate(a):ax.text(i-w/2,v+max(a+b)*.024,f'{v:.2f}',ha='center',fontsize=9)
 for i,v in enumerate(b):ax.text(i+w/2,v+max(a+b)*.024,f'{v:.2f}',ha='center',fontsize=9)
 ax.set_ylim(0,max(a+b)*1.23);ax.spines[['right','top']].set_visible(False);ax.grid(axis='y',alpha=.22);ax.set_axisbelow(True)
keys=['mean_mm','RMS_mm','P95_mm','max_mm'];bars(axs[0,0],['MAE','RMS','P95','Max'],[m['A']['all'][k] for k in keys],[m['B']['all'][k] for k in keys],'Actual native held widths · 274 rows','Absolute error (mm)')
bars(axs[0,1],['Near root\n51','Near tip\n52'],[m['A'][k]['mean_mm']for k in ['near_root','near_tip']],[m['B'][k]['mean_mm']for k in ['near_root','near_tip']],'Endpoint region held MAE','Error (mm)')
rows=r['piece_rows'];a=axs[1,0];x=np.arange(len(rows));a.bar(x-.18,[z['A']['held']['mean_mm']for z in rows],.36,color=C[0]);a.bar(x+.18,[z['B']['held']['mean_mm']for z in rows],.36,color=C[1]);a.set_xticks(x,[('K'if z['source']=='Kimi'else'A')+str(z['owner'])+'\n'+str(z['held_count']) for z in rows],fontsize=9);a.set_xlabel('Native owner / held rows');a.set_ylabel('MAE (mm)');a.set_title('Every actual target worsens',loc='left',fontsize=12,weight='bold');a.spines[['top','right']].set_visible(False);a.grid(axis='y',alpha=.2);a.set_axisbelow(True)
bars(axs[1,1],['Kimi','Akari','All macro'],[100*r['source_macro_normalized_MAE'][k]['A']for k in ['Kimi','Akari-Kira']]+[100*r['piece_macro_normalized_MAE']['A']],[100*r['source_macro_normalized_MAE'][k]['B']for k in ['Kimi','Akari-Kira']]+[100*r['piece_macro_normalized_MAE']['B']],'Piece-balanced normalized MAE','Percent of native held maximum')
fig.suptitle('Native width template library does not transfer',x=.065,y=.98,ha='left',color='#173348',fontsize=20,weight='bold')
fig.text(.065,.925,'4 genuine source assets • 48 common sparse measurements • same known native arc gauge • 0/5 outcome gates',fontsize=10,color='#3e566c')
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=C[0],label='A · Shape-preserving PCHIP (6 editable widths)'),Patch(color=C[1],label='B · Developer width family (3 continuous + category)')],loc='lower center',ncol=2,frameon=False,fontsize=10)
fig.tight_layout(rect=[.035,.065,.98,.875]);fig.savefig(sys.argv[2],dpi=170,bbox_inches='tight',facecolor=fig.get_facecolor())
