"""Reporting-only actual native source material soles and observed dev phase trajectories."""
from pathlib import Path
import sys,numpy as np,json
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
D=Path(__file__).resolve().parent;C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(C/'base/qa'))
from posed_glb import PosedGLB
g=PosedGLB(C/'dist/pilot/anime-pilot-quad.glb');dom=np.load(D/'private-sole-domain-corrected.npz');dev=np.load(D/'private-source-dev-soles-corrected.npz');leg=g.parts(only=['Legs/0'])[0];x=leg.points;F=leg.triangles;I=dom['I'];P=x[dom['first']];sole=P[dom['l_sole_weld_ids']]
fig,axs=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
# Actual source physical triangular wire, crop only actual material lower boot around one side.
mask=(P[I].mean(1)[:,0]>0)&(P[I].mean(1)[:,1]<.18);Q=P[I[mask]]
for a,dim,lab in [(axs[0,0],[2,1],('native Z (mm)','world Y (mm)')),(axs[0,1],[2,0],('native Z (mm)','native X (mm)'))]:
 tr=Q[:,:,dim]*1000;seg=np.concatenate([tr[:,[0,1]],tr[:,[1,2]],tr[:,[2,0]]]);a.add_collection(LineCollection(seg,color='#9ca8b4',lw=.18,alpha=.5));p=sole[:,dim]*1000;a.scatter(p[:,0],p[:,1],s=5,color='#a34d3f',label='actual source sole vertices');a.autoscale();a.set_aspect('equal');a.set_xlabel(lab[0]);a.set_ylabel(lab[1]);a.legend(fontsize=8)
axs[0,0].set_title('Actual left source boot, physical side wire');axs[0,1].set_title('Actual source material lower surface, plan')
floor=float(np.median([np.quantile(dev[c][:,j,:,1]*1000,.05,axis=1).min()for c in ['Walk_Loop','Run_Loop']for j in range(2)]))
for a,c in zip(axs[1],['Walk_Loop','Run_Loop']):
 y=np.quantile(dev[c][:,:,:,1]*1000,.05,axis=2)
 for j,s in enumerate(['L','R']):a.plot(dev['phases'],y[:,j],label=s,lw=2)
 a.axhspan(floor+3,floor+7,color='#a4b98d',alpha=.25,label='low-band sensitivity');a.axhline(floor+5,ls='--',color='#638052',lw=1);a.set_title('Actual source '+c+' | sole lower p05 Y');a.set_xlabel('Source normalized phase');a.set_ylabel('Native world Y (mm)');a.grid(alpha=.25);a.legend(fontsize=8)
fig.suptitle('Actual source-only boot support acquisition; floor proxy, not a measured ground surface')
fig.savefig(D/'actual-source-sole-corrected.png',dpi=155);plt.close(fig)
