"""Reader-only plot of exact recorded disjoint source region counts, no new analysis fit."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
D=Path(__file__).resolve().parent
q=json.loads((D/'receipts/body/reduction-receipt.json').read_text())
keys=['hand_digit','foot_toes','leg','arms','neck','torso']
names=['PC original','PC protected 13k','PC guard limit 12,126','Author Mobile']
labels=['Hand / digits','Foot / toes','Leg','Arms','Neck','Torso']
rows=[q['PC_regions'],q['checkpoints']['13000']['region_faces'],q['checkpoints']['11800']['region_faces'],q['Mobile_regions']]
assert [sum(r.values())for r in rows]==[16704,13000,12126,3500]
colors=['#744fc6','#cf8e37','#5390bc','#6e9db2','#b77e8b','#3f8a72']
fig,ax=plt.subplots(figsize=(10,3.25),dpi=150)
fig.patch.set_facecolor('#f7f6f2');ax.set_facecolor('#f7f6f2')
y=np.arange(4);left=np.zeros(4)
for k,lab,col in zip(keys,labels,colors):
 v=np.array([r[k]for r in rows]);ax.barh(y,v,left=left,height=.56,label=lab,color=col)
 for i,a in enumerate(v):
  if a>=800:ax.text(left[i]+a/2,i,f'{a:,}',ha='center',va='center',fontsize=8,color='white',fontweight='bold')
 left+=v
for i,t in enumerate(left):ax.text(t+130,i,f'{int(t):,} T',va='center',fontsize=9)
ax.set_yticks(y,names);ax.invert_yaxis();ax.set_xlim(0,18100);ax.spines[['top','right','left','bottom']].set_visible(False);ax.tick_params(axis='both',length=0,colors='#25364b');ax.set_xticks([])
ax.legend(loc='lower center',bbox_to_anchor=(.5,-.27),fontsize=8,ncol=6,frameon=False);ax.set_title('Disjoint native region allocation — 74.7% of PC→13k savings from torso',loc='left',fontsize=13,fontweight='bold',color='#24394e')
fig.tight_layout();fig.savefig(D/'figures/region-budget.png',facecolor=fig.get_facecolor(),bbox_inches='tight');plt.close(fig)
