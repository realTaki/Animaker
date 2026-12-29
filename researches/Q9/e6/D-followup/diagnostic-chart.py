"""Actual native scored fresh D states; original guard remains separate."""
from pathlib import Path
import json,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).resolve().parent;r=json.load(open(D/'result-d.json'));F=[x for x in r['states']if x['fresh_held']]
fig,axs=plt.subplots(2,1,figsize=(12,7),gridspec_kw={'height_ratios':[2,1]},layout='constrained');x=np.arange(len(F));ax=axs[0]
for k,off,col in [('C',-.18,'#bd6143'),('D',.18,'#458a7c')]:
 ax.bar(x+off,[t[k]['target_dynamic_gap_mm']for t in F],.36,label=f'{k} actual native',color=col)
ax.axhline(.01,color='#333333',linestyle='--',linewidth=.7,label='original local 0.010 mm goal')
ax.axhline(0,color='#333333',linewidth=.7);ax.set_xticks(x,[f"{t['weights'][0]}/{t['weights'][1]}\n{t['pose']}"for t in F],fontsize=8);ax.set_ylabel('Actual target pair signed gap (mm)');ax.grid(axis='y',alpha=.22);ax.legend(fontsize=9)
ax=axs[1]
for k,off,col in [('C',-.18,'#bd6143'),('D',.18,'#458a7c')]:ax.bar(x+off,[t[k]['new_self_pairs']for t in F],.36,label=f'{k} new source-relative pairs',color=col)
ax.set_xticks(x,[t['pose']for t in F],fontsize=8);ax.set_ylabel('New strict self pair IDs');ax.set_ylim(0,max(1.1,max(t[k]['new_self_pairs']for t in F for k in ('C','D'))+.1));ax.legend(fontsize=9)
fig.suptitle('Q9/e6 D — actual 12 fresh native held states, diagnostic after original qualification STOP',fontsize=14)
fig.savefig(D/'actual-native-held-chart.png',dpi=145);plt.close(fig)
