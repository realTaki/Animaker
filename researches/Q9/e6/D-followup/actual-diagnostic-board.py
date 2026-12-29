"""Actual old native source/C wire + explicitly in-memory D feasibility scalar chart."""
import sys,json
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
D=Path(__file__).resolve().parent;R=D.parent
sys.path.insert(0,str(Path(sys.argv[1])/'base/qa'));sys.path.insert(0,str(R/'C-followup'))
from posed_glb import PosedGLB
from local_control import prepare
from pair_diagnostics import sep
z=prepare(Path(sys.argv[1]));F=z['GF'];faces=z['faces'];historical=json.load(open(D/'physical-feasibility.json'));pre=json.load(open(D/'pair-diagnostics.json'));author=json.load(open(D/'historical-author-overlap.json'))
# Actual previously observed .8/.2 native half lateral, not fresh D held.
weights={'Chest_L':.8,'Spine_L':.2};world={}
for k in ('source','C'):
 p=(R/'C-followup' if k=='C' else R)/'private'/f'{k}.glb';m=PosedGLB(p)
 g=next(x.points for x in m.parts(morphs=weights,clip='Side',time=.5)if x.name=='garment/0')
 raw=np.load(p.parent/f'{k}-raw-map.npz')['garment_raw'];_,i=np.unique(raw,return_index=True);world[k]=g[i]*1000
fig=plt.figure(figsize=(13,7),layout='constrained');gs=fig.add_gridspec(2,3,height_ratios=[1,1])
base=world['source'];focus=np.unique(F[[297,2314,251,298]]);center=base[focus].mean(0);yaw=np.deg2rad(55);proj=np.stack([np.array([np.cos(yaw),0,-np.sin(yaw)]),[0,1,0]],axis=1);x=(base-center)@proj;w=x[F[faces]].reshape(-1,2);lo=w.min(0)-2;hi=w.max(0)+2
for j,k in enumerate(('source','C')):
 ax=fig.add_subplot(gs[0,j]);p=world[k];q=(p-center)@proj;tri=q[F[faces]]
 ax.add_collection(PolyCollection(tri,facecolors='#d3e2ec',edgecolors='#54788a',linewidths=.25,alpha=.65))
 for pair,color in [([297,2314],'#c95b38'),([251,298],'#438975')]:
  ax.add_collection(PolyCollection(q[F[pair]],facecolors=color,edgecolors='#222222',linewidths=.7,alpha=.68))
 ax.set(xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),aspect='equal');ax.set_xticks([]);ax.set_yticks([])
 ax.set_title(f'Actual {k} native wire / historical .8/.2 / half-side')
 ax.text(.02,.02,'orange 297/2314 • green 251/298',transform=ax.transAxes,fontsize=8)
ax=fig.add_subplot(gs[0,2]);ax.axis('off')
ax.text(0,.95,'True native neutral gap',weight='bold',fontsize=14)
ax.text(0,.76,'Rest +0.000736 mm\nHalf-side −0.001367 mm\nFull-side −0.003473 mm',fontsize=12)
ax.text(0,.39,'Zero-morph lateral contact\nalready inherited; neutral exact.',fontsize=11)
ax=fig.add_subplot(gs[1,:2]);rows=[x for x in historical['historical_rows']if x['pose'] in ('side','sidehalf') and x['weights'][1]>0]
# Preflight actual C historical baseline and analytical predicted fixed axis margin.
before=[next(p['SAT_max_margin_mm']for p in pre['rows']if p['weights']==r['weights'] and p['pose']==r['pose'])for r in rows]
after=[r['dynamic_edge_axis_gap_mm']for r in rows];x=np.arange(len(rows));ax.bar(x-.19,before,.38,label='C actual native separation',color='#bf6545');ax.bar(x+.19,after,.38,label='D in-memory feasibility (not export)',color='#4a8b80')
ax.axhline(0,color='#202020',linewidth=.6);ax.axhline(.01,color='#292929',linewidth=.6,linestyle='--',label='0.010 mm goal')
ax.set_xticks(x,[f"{r['weights'][0]}/{r['weights'][1]}\n{r['pose'].replace('sidehalf','half-side')}"for r in rows],fontsize=8);ax.set_ylabel('Signed separating gap (mm)');ax.legend(fontsize=8,loc='upper left');ax.grid(axis='y',alpha=.25)
ax=fig.add_subplot(gs[1,2]);ax.axis('off')
ax.text(0,.95,'Qualification STOP',weight='bold',fontsize=14,color='#a4482e')
ax.text(0,.76,'24/24 active gaps positive\n8/8 alternate contact is\ntrue historical author pair',fontsize=11)
ax.text(0,.37,'Body anchor gap 0.499553 mm\n< frozen 0.500000 mm.\nUnseen 12 held NOT RUN.\nNo D GLB produced.',fontsize=10)
fig.suptitle('Q9/e6 D physical feasibility — true known-source crease, no new native candidate',fontsize=16)
fig.savefig(D/'actual-diagnostic-board.png',dpi=150);plt.close(fig)
