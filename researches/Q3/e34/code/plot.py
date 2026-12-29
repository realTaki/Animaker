from pathlib import Path
import sys,json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
r=json.loads(Path(sys.argv[1]).read_text());fig,axs=plt.subplots(1,2,figsize=(10.8,4.5),facecolor='#f8fafc')
owners=[2,13,14];safe=[sum(z['safe_px']for v in r['by_view']for z in v['owners']if z['owner']==o)for o in owners];shared=[r['shared_count_per_owner'][str(i)]for i in owners]
a=axs[0];x=np.arange(3);ww=.32;a.bar(x-ww/2,safe,ww,color='#aab5c3',label='Safe owner interior');a.bar(x+ww/2,shared,ww,color='#28799c',label='Both cue strengths qualify');a.set_xticks(x,['Owner 2','Owner 13','Owner 14']);a.set_ylabel('Pixels, four source views');a.set_title('Native source interior signal',loc='left',weight='bold')
for k,v in enumerate(safe):a.text(k-ww/2,v+600,f'{v:,}',ha='center',fontsize=9)
for k,v in enumerate(shared):a.text(k+ww/2,v+600,f'{v:,}',ha='center',fontsize=9)
a.set_ylim(0,max(safe)*1.18);a.legend(frameon=False,loc='upper right',fontsize=9)
b=axs[1];v=r['view_shared_counts'];y=np.arange(4);b.bar(y,v,color=['#28799c'if q else '#acb6c3'for q in v]);b.set_xticks(y,[f'{z["yaw_pitch"][0]}°\n{z["yaw_pitch"][1]:+}° pitch'for z in r['by_view']]);b.set_ylabel('Shared eligible pixels');b.set_title('Only two source views supply signal',loc='left',weight='bold')
for k,n in enumerate(v):b.text(k,n+80,f'{n:,}',ha='center',fontsize=10)
b.set_ylim(0,max(v)*1.15);b.axhline(40,color='#ba765f',ls='--',lw=1.2,label='Per-view ≥40');b.legend(frameon=False,fontsize=9)
for ax in axs:ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.23);ax.set_axisbelow(True)
fig.suptitle('Pigment direction assay: source availability STOP',x=.055,y=.98,ha='left',color='#18344a',weight='bold',fontsize=19)
fig.text(.055,.90,'Actual native Akane albedo • unsigned texture energy/coherence only • no predicted orientation or held data',fontsize=10,color='#4b6073')
fig.tight_layout(rect=[.04,.03,.98,.84]);fig.savefig(sys.argv[2],dpi=170,bbox_inches='tight',facecolor=fig.get_facecolor())
