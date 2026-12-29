"""Actual frozen scalar measurements, no fit."""
import json,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from mapped_motion import D
e=json.loads((D/'evaluation-result.json').read_text());r=[x for x in e['states']if x['phase'].startswith('held')]
x=np.arange(len(r));fig,ax=plt.subplots(2,1,figsize=(11,6),sharex=True,layout='constrained')
for a,color in [('A','#b54d48'),('B','#3a8090')]:
 ax[0].semilogy(x,[z['arms'][a]['RMS_mm']for z in r],'-o',color=color,label=a,ms=3);ax[1].plot(x,[z['arms'][a]['actual_novel_total']for z in r],'-o',color=color,label=a,ms=3)
for a in ax:
 for q in (7.5,15.5,23.5):a.axvline(q,color='#aaaaaa',lw=.6)
 a.grid(alpha=.22);a.legend()
ax[0].axhline(.002,color='#777777',ls='--',label='Absolute RMS threshold');ax[0].legend();ax[0].set(ylabel='Actual source full8 RMS (mm, log)',title='Same four influence slots: original strongest4 vs qualified equivalent-class sums')
ax[1].set(ylabel='New actual proper pair occurrences',xlabel='Actual held native pose states (each key and adjacent midpoint)')
for i,n in enumerate(('Run_Loop','Guard','Walk_Loop','Idle_Glove')):ax[1].text(3.5+8*i,ax[1].get_ylim()[1]*.9,n,ha='center',fontsize=9)
fig.suptitle('Q9/e38 — 32 actual held native pose states, six-owner context\nB preserves actual inherited source pair identities; source itself is not collision-free',fontsize=12)
fig.savefig(D/'actual-metric-chart.png',dpi=145)
