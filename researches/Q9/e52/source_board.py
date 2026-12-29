"""Reporting only actual known CC0 source ring tracing and source train curve support."""
from pathlib import Path
import json,numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
D=Path(__file__).resolve().parent;O=Path('${ANIMAKE_Q9_E3_ORIGINAL_STUDY}')
a=np.load(O/'private-sleeve-chart.npz');s=np.load(D/'private-akane-distal-grid.npz');P=a['P']*1000;F=a['F'][a['source_faces']];sel=s['original_quad_ids'].ravel();G=s['native_original_global_grid'];q=a['F'][sel]
fig,axs=plt.subplots(1,3,figsize=(12,4),constrained_layout=True)
for ax,axes,title in zip(axs[:2],[(0,1),(0,2)],['Actual XY (front chart)','Actual XZ (top chart)']):
 c=P[:,list(axes)];ax.add_collection(PolyCollection(c[F],facecolors='#d2d8de',edgecolors='#79869a',linewidths=.25,alpha=.55));ax.add_collection(PolyCollection(c[q],facecolors='#8ab4dc',edgecolors='#29629d',linewidths=.4,alpha=.7))
 for row in G:
  z=np.r_[row,row[0]];ax.plot(*c[z].T,color='#17467e',lw=.7)
 ax.plot(*c[np.r_[G[0],G[0,0]]].T,color='#ba252c',lw=1.8);ax.plot(*c[np.r_[G[-1],G[-1,0]]].T,color='#ba252c',lw=1.8);ax.autoscale();ax.set_aspect('equal');ax.set_title(title);ax.set_xlabel('mm');ax.set_ylabel('mm')
t=json.loads((D/'akane-source-train-contact.json').read_text())['rows']
for row in t:axs[2].plot(np.arange(1,8),row['actual_source_native_interior_row_midpoint_RMS_mm'],'.-',label=row['input'])
axs[2].set(title='Known native midpoint chord error',xlabel='Actual source interior row',ylabel='RMS mm');axs[2].grid(alpha=.25);axs[2].legend(fontsize=8)
fig.suptitle('CC0 Akane original outer sleeve: actual distal 9 × 32 subband; red rings are exact fixed interfaces. No candidate.')
fig.savefig(D/'actual-source-ring-qualification.png',dpi=155);plt.close(fig)
