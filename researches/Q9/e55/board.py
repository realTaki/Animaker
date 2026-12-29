"""Reporting-only actual source native development geometry/qualifier diagnostics; no candidate."""
from source import *
import matplotlib;matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Patch
q=json.load(open(D/'qualification.json'));c=cfg();g,p,z=source();P=native(p,z,c['developmentPoses'][0]);F=z['F'];G=[x['actualSourceRestRawVertexIDs']for x in q['actualDifferentGroupRows']]
affected=np.isin(F,np.unique(np.concatenate(G))).any(1);assert affected.sum()==133
cols=np.tile([.70,.75,.80],(len(F),1));cols[affected]=[.92,.25,.24]
fig=plt.figure(figsize=(12,6.8),facecolor='#f5f7fa',dpi=180)
gs=fig.add_gridspec(2,3,width_ratios=[1,1,1.65],height_ratios=[3,1],wspace=.24,hspace=.20)
n=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]);n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-30)
for j,d in enumerate([1,-1]):
 ax=fig.add_subplot(gs[0,j]);r=np.array([d,0,0]);up=np.array([0,1,0]);camera=np.array([0,0,d]);xyz=P[F]@np.stack([r,up,camera]).T;idx=np.argsort(xyz[:,:,2].mean(1));shade=.68+.32*np.abs(n@camera)
 ax.add_collection(PolyCollection(xyz[idx,:,:2],facecolors=cols[idx]*shade[idx,None],edgecolors='none',linewidths=0));for_marker=P[[a[0]for a in G]];pt=for_marker@np.stack([r,up]).T;ax.scatter(pt[:,0],pt[:,1],s=14,facecolors='none',edgecolors='#c92637',linewidths=.8);ax.set_aspect('equal');ax.autoscale_view();ax.axis('off');ax.set_title(('Front'if d==1 else'Back')+' original native coat',fontweight='bold',fontsize=10)
ax=fig.add_subplot(gs[0,2]);ax.set_facecolor('#f5f7fa');x=q['actualDifferentGroupRows'];y=q['actualDifferingGroupObservedMaxGapEachMm'];xx=[v['actualMaxPositiveWeightDelta']for v in x]
ax.scatter(xx,y,c='#bb3f3e',s=40);ax.set_yscale('log');ax.set_xscale('log');ax.axhline(.5,ls='--',color='#c07e33',label='Required .5 mm');ax.axhline(2,ls=':',color='#d43d42',label='Required max 2 mm');ax.set_xlabel('Max difference in normalized effective global W');ax.set_ylabel('Observed max native gap (mm)');ax.grid(True,which='both',alpha=.18);ax.legend(loc='upper right',fontsize=8);ax.set_title('16 actual source non-equal weight groups',fontweight='bold',fontsize=10)
for i,(a,b) in enumerate(zip(xx,y)):
 if b==max(y):ax.annotate(f'LARGEST {b:.6f} mm',(a,b),xytext=(12,12),textcoords='offset points',fontsize=8,fontweight='bold')
ax=fig.add_subplot(gs[1,:]);ax.axis('off');ax.text(0,.72,'STOP: 0/16 source groups reach 0.5 mm; maximum is 0.000159 mm in the fixed native development poses.',transform=ax.transAxes,fontweight='bold',fontsize=13,color='#aa2937')
ax.text(0,.43,'Native known source: 3,980 exact-rest coincident groups, 16 with different global weight identity, 133 original affected triangles.',transform=ax.transAxes,fontsize=10)
ax.text(0,.17,'Red = actual original affected faces; markers are actual projected source coordinates, may be occluded. No alternate weld, held pose or geometry edit.',transform=ax.transAxes,fontsize=10)
fig.suptitle('Different skin weight identity does not imply meaningful separation in these source poses',x=.04,y=.97,ha='left',fontsize=15,fontweight='bold');fig.subplots_adjust(left=.04,right=.97,top=.87,bottom=.03)
fig.savefig(D/'actual-weld-source-stop.jpg',dpi=180,bbox_inches='tight',pil_kwargs={'quality':95});plt.close(fig)
