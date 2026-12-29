from pathlib import Path
import json,sys,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
r=json.loads(Path(sys.argv[1]).read_text());rows=r['actual_pose_results'][0]['actual_owner_caps'];C=['#3e729f','#ba8068'];fig,axs=plt.subplots(2,2,figsize=(11,7),facecolor='#f8fafc')
def bars(ax,labels,a,b,title,y,fmt='%.2f'):
 x=np.arange(len(labels));w=.33;ax.bar(x-w/2,a,w,color=C[0]);ax.bar(x+w/2,b,w,color=C[1]);ax.set_xticks(x,labels);ax.set_ylabel(y);ax.set_title(title,loc='left',fontsize=12,weight='bold')
 for i,v in enumerate(a):ax.text(i-w/2,v+max(a+b)*.028,fmt%v,ha='center',fontsize=9)
 for i,v in enumerate(b):ax.text(i+w/2,v+max(a+b)*.028,fmt%v,ha='center',fontsize=9)
 ax.set_ylim(0,max(a+b)*1.24);ax.spines[['right','top']].set_visible(False);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
bars(axs[0,0],['Owner 33','Owner 65'],[z['A_topology']['T']for z in rows],[z['B_topology']['T']for z in rows],'Original closed physical face count','Triangles','%.0f')
bars(axs[0,1],['Owner 33','Owner 65'],[z['A_incident_q']['median']for z in rows],[z['B_fan_q']['median']for z in rows],'Actual local incident median triangle quality','q, ideal 1','%.6f')
ax=axs[1,0];x=np.arange(2);w=.3;A=[z['A_strict_contacts']['all']for z in rows];B=[z['B_strict_contacts']['all']for z in rows];new=[z['new_contact_count']['all']for z in rows];ax.bar(x-w/2,A,w,color=C[0],label='Original');ax.bar(x+w/2,np.array(B)-new,w,color=C[1],label='Candidate existing');ax.bar(x+w/2,new,w,bottom=np.array(B)-new,color='#d45851',label='New IDs')
for i,v in enumerate(A):ax.text(i-w/2,v+1,str(v),ha='center',fontsize=10)
for i,v in enumerate(B):ax.text(i+w/2,v+1,f'{v} ({new[i]} new)',ha='center',fontsize=10)
ax.set_ylim(0,100);ax.set_xticks(x,['Owner 33','Owner 65']);ax.set_ylabel('Strict external pair identities');ax.set_title('Lower totals hide novel contacts (all four poses)',loc='left',weight='bold',fontsize=12);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);ax.spines[['right','top']].set_visible(False)
ax=axs[1,1];x=np.arange(2);v=[z['actual_endpoint_max_displacement_mm']*1000 for z in rows];ax.bar(x,v,color='#6298a5');ax.axhline(10,color='#526476',ls='--',label='10µm guard');ax.set_ylim(0,12);ax.set_ylabel('Maximum displacement (µm)');ax.set_xticks(x,['Owner 33','Owner 65']);ax.set_title('Tiny geometric change, no visible benefit',loc='left',weight='bold',fontsize=12)
for i,y in enumerate(v):ax.text(i,y+.25,f'{y:.2f}',ha='center',fontsize=10)
ax.text(.5,7.0,'8/8 actual rest geometric images identical\n0 visible cap pixels in all eight',ha='center',color='#43576b',fontsize=10);ax.legend(frameon=False,loc='upper right',fontsize=9);ax.spines[['top','right']].set_visible(False)
fig.suptitle('Tiny-cap apex conversion: physical gates reject',x=.065,y=.98,ha='left',fontsize=20,weight='bold',color='#173348')
fig.text(.065,.925,'Actual Kimi native two-cap retopo • same source rig and surrounding context • 10 fewer faces • 6/8 gates',fontsize=10,color='#3e566c')
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=C[0],label='A · Original native finite cap'),Patch(color=C[1],label='B · Local physical apex'),Patch(color='#d45851',label='Novel strict pairs (B)')],loc='lower center',ncol=3,frameon=False,fontsize=10)
fig.tight_layout(rect=[.035,.065,.98,.88]);fig.savefig(sys.argv[2],dpi=170,bbox_inches='tight',facecolor=fig.get_facecolor())
