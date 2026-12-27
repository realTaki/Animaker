import json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
ROOT=Path(__file__).parent
sys.path.insert(0,str(ROOT))
from experiment import build,desired,Y,N,AROUND
D=json.load(open(ROOT/'result.json'))
fig,axs=plt.subplots(3,3,figsize=(12,11),sharex=True,sharey=True,layout='constrained')
fig.suptitle('Controlled coupled hair clearance · independently authored physical mesh fixtures',fontsize=17,weight='bold')
colors=['#215e9e','#dc9229','#6d4a9c']
for row,E in enumerate(D['results'][:3]):
 c=E['case']
 for col,R in enumerate(E['methods']):
  a=axs[row,col];X=np.asarray(R['centerX']);names,P,F,_=build(c,X)
  # Draw actual orthogonal section triangle projections, not newly
  # generated appearance art. z-view keeps the y-dependent shape evident.
  for p,f,n in zip(P[c['n']:],F[c['n']:],names[c['n']:]):
   col0='#a2a8ae'if n!='root'else'#59616a';alpha=.35 if n!='root'else .56
   a.add_collection(PolyCollection(p[f][:,:,:2],facecolors=col0,edgecolors='none',alpha=alpha))
  for i,(p,f) in enumerate(zip(P[:c['n']],F[:c['n']])):
   a.add_collection(PolyCollection(p[f][:,:,:2],facecolors=colors[i],edgecolors='none',alpha=.85))
   ring=p[:N*AROUND].reshape(N,AROUND,3)
   for k in range(0,N,4):a.plot(ring[k,[0,6],0],ring[k,[0,6],1],color='white',alpha=.55,lw=.6)
   a.plot(X[i],Y,'--',color='#172235',alpha=.72,lw=.8)
  # source-neutral authored guide dotted, fixed common shape, not a target image
  for q in desired(c):a.plot(q,Y,':',color='#eeeeee',alpha=.9,lw=1)
  ok=R['geometryOK'];a.set_title(f"{R['method']} • {'PASS' if ok else 'FAIL'}\nMax turn {R['maxTurn']:.1f}° | strict non-root {R['nonrootCrossCount']}\np95 {R['p95Turn']:.1f}° | root {R['rootContactCount']} exact",fontsize=10,color='#174b31'if ok else '#a32626')
  a.set(xlim=(-.34,.49),ylim=(-.04,1.24),aspect='equal')
  a.grid(alpha=.15)
  if col==0:a.set_ylabel(f"{c['name']} ({c['split']})\nlongitudinal coordinate",fontsize=10)
  if row==2:a.set_xlabel('lateral coordinate')
fig.legend(handles=[Patch(facecolor='#a2a8ae',alpha=.35,label='closed obstacle'),Patch(facecolor='#59616a',alpha=.55,label='frozen root block'),*[Patch(facecolor=x,label=f'physical strand {i+1}')for i,x in enumerate(colors)],Line2D([0],[0],color='#172235',ls='--',label='actual centerline')],loc='outside lower center',ncol=6,fontsize=9)
fig.savefig(ROOT/'controlled-clearance-physical-mesh-comparison.jpg',dpi=160,facecolor='white',quality=92) if False else fig.savefig(ROOT/'controlled-clearance-physical-mesh-comparison.jpg',dpi=160,facecolor='white',pil_kwargs={'quality':92})
