"""Plot real frozen disjoint A/C allocation; no geometry inference or rerender."""
from pathlib import Path
import json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).resolve().parent;B=D.parent
# On the staged archive, use the explicit previous canonical e13 receipt as CLI input.
import sys
prior=Path(sys.argv[1]) if len(sys.argv)>1 else B/'receipts/body/reduction-receipt.json'
q=json.load(open(prior));c=json.load(open(D/'receipts/reduction-receipt.json'))
keys=['hand_digit','foot_toes','leg','arms','neck','torso']
a=q['checkpoints']['11800']['region_faces'];b=c['region_faces'];assert sum(a.values())==sum(b.values())==12126
labels=['Hands','Feet','Legs','Arms','Neck','Torso'];colors=['#744fc6','#cf8e37','#5390bc','#6e9db2','#b77e8b','#3f8a72']
fig,ax=plt.subplots(figsize=(10.9,2.8),dpi=140);fig.patch.set_facecolor('#f7f6f2');ax.set_facecolor('#f7f6f2')
left=np.zeros(2)
for k,l,col in zip(keys,labels,colors):
 v=np.array([a[k],b[k]]);ax.barh([0,1],v,left=left,color=col,label=f'{l} {b[k]-a[k]:+d} T',height=.52)
 for y,t in enumerate(v):
  if t>750:ax.text(left[y]+t/2,y,f'{t:,}',ha='center',va='center',color='white',fontweight='bold',fontsize=9)
 left+=v
for x,y in enumerate(left):ax.text(y+120,x,'12,126 T',va='center',fontsize=10,color='#25364b')
ax.set_xlim(0,13600);ax.set_yticks([0,1],['A · blanket locked','C · selective lock']);ax.invert_yaxis();ax.spines[['top','left','right','bottom']].set_visible(False);ax.set_xticks([]);ax.tick_params(axis='both',length=0)
ax.set_title('736 triangles moved — same budget, 74.4% lower sampled RMS',loc='left',fontweight='bold',fontsize=13,color='#24394e')
ax.legend(loc='lower center',bbox_to_anchor=(.5,-.34),ncol=3,frameon=False,fontsize=8.5)
fig.tight_layout();fig.savefig(D/'figures/allocation-chart.png',facecolor=fig.get_facecolor(),bbox_inches='tight');plt.close(fig)
