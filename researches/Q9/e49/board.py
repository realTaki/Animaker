"""Source actual eligibility diagnostic, no new geometry or held view scoring."""
from source import *
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Patch
q=json.load(open(D/'qualification.json'));c=cfg();O=D/'private-source-qualification';x=np.load(O/'source-qualification.npz')
assert not q['actualSourceQualificationPass'] and S(O/'source-qualification.npz')==q['actualSourcePrivateQualificationSHA256']
P=np.fromfile(O/'originalRest/bodytri.bin','<f8').reshape(-1,3,3)
assert len(P)==24712
a,b=x['actualEligibleA'],x['actualEligibleB'];assert int(a.sum())==588 and int(b.sum())==210 and np.all(~b|a)
base=np.array([.68,.73,.77]);colors=np.tile(base,(len(P),1));colors[a]=[.94,.52,.23];colors[b]=[.14,.59,.42]
fig=plt.figure(figsize=(11.0,6.8),facecolor='#f5f7fa',dpi=180);gs=fig.add_gridspec(2,3,height_ratios=[3,1.4],width_ratios=[1,1,1.55],wspace=.15,hspace=.22)
for j,yaw in enumerate([0,180]):
 ax=fig.add_subplot(gs[0,j]);ax.set_facecolor('#f5f7fa');rot=axes(yaw,0);Q=P@rot.T;ord=np.argsort(Q[:,:,2].mean(1));n=np.cross(P[:,1]-P[:,0],P[:,2]-P[:,0]);n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-30);light=.72+.28*np.abs(n@rot[2]);col=colors*light[:,None]
 ax.add_collection(PolyCollection(Q[ord,:,:2],facecolors=col[ord],edgecolors='none',linewidths=0));ax.autoscale_view();ax.set_aspect('equal');ax.axis('off');ax.set_title(('Front'if j==0 else'Back')+' actual source body',fontsize=10,fontweight='bold')
ax=fig.add_subplot(gs[0,2]);ax.set_facecolor('#f5f7fa')
names=['Rest','Greet .31','Offer .37','Cloth 1.17','All four','Rest + 2-ring','All four + 2-ring']
values=[v['actualFaceQualifiedAllDirectionsCount']for v in q['actualSourceDevelopment']]+[q['actualSourceAllFourPosesQualifiedBeforeHalo'],int(a.sum()),int(b.sum())]
y=np.arange(len(names));bar=ax.barh(y,values,color=['#7d8b9a']*4+['#788b9a','#ef853a','#23966b']);ax.set_yticks(y,names);ax.invert_yaxis();ax.set_xlabel('Native source body triangles');ax.set_xlim(0,1600);ax.grid(axis='x',alpha=.2);ax.spines[['top','right','left']].set_visible(False)
for j,v in enumerate(values):ax.text(v+28,j,str(v),va='center',fontsize=9)
ax.axvline(500,ls='--',color='#b82931',lw=1.2)
ax.set_title('Actual fixed source qualification',fontsize=11,fontweight='bold')
bax=fig.add_subplot(gs[1,:]);bax.axis('off')
bax.legend(handles=[Patch(color='#aebac4',label='Not qualified / protected'),Patch(color='#ef853a',label='Rest-only eligible, not all poses'),Patch(color='#23966b',label='All 4 poses eligible')],loc='upper center',bbox_to_anchor=(.5,1.14),ncol=3,frameon=False,fontsize=10)
bax.text(.01,.72,'STOP: 210 matched eligible triangles < 500 required. 0.85% of selected body, 0.064% of complete role.',fontsize=14,fontweight='bold',color='#a22532',transform=bax.transAxes)
bax.text(.01,.45,'Actual source 24,712T closed body; 53,776T named opaque garment context; 7 barycentric stations × 26 camera directions.',fontsize=10,transform=bax.transAxes)
bax.text(.01,.26,'Actual anatomy shown as projected source geometry (x-ray eligibility diagnostic), not an edited body or stock color render.',fontsize=10,transform=bax.transAxes)
bax.text(.01,.07,'Conservative 2mm ray clearance + 2 source adjacency rings. No candidate export, hidden body deletion or held evaluation.',fontsize=10,transform=bax.transAxes)
fig.suptitle('Can an outfit-specific hidden-face display LOD remove a meaningful native body budget?',x=.04,y=.98,ha='left',fontweight='bold',fontsize=15)
fig.subplots_adjust(left=.04,right=.97,top=.87,bottom=.02)
fig.savefig(D/'actual-source-coverage.jpg',dpi=180,bbox_inches='tight',pil_kwargs={'quality':95});plt.close(fig)
