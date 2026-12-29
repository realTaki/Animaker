"""Actual source-only topology and observed silhouette diagnostic after qualified stop."""
from source import *
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
g,p,pr,raw,sel=source();r=rim(p,sel,raw,g);Q=p.points*1000;F=p.triangles;X=r['point']*1000
def cross(a,b,c):
 u=b-a;v=c-a;return u[0]*v[1]-u[1]*v[0]
hits=[];xy=X[:,:2]
for i in range(len(xy)):
 for j in range(i+2,len(xy)):
  if (j+1)%len(xy)==i:continue
  a,b,c,d=xy[i],xy[(i+1)%len(xy)],xy[j],xy[(j+1)%len(xy)]
  if cross(a,b,c)*cross(a,b,d)<0 and cross(c,d,a)*cross(c,d,b)<0:hits.append([i,j])
assert len(hits)==4
nouter=4992;layers=[int((sel<nouter).sum()),int(((sel>=nouter)&(sel<2*nouter)).sum()),int((sel>=2*nouter).sum())]
q=json.load(open(D/'loop-search-result.json'));fig,ax=plt.subplots(2,3,figsize=(12,8.1),layout='constrained');fig.suptitle('Actual Willow native boot: toe disk portal fails, hollow shell must be preserved',fontsize=16)
# Side projection: selected true source triangles, not a candidate render.
tri=Q[F[:nouter]][:,:,[2,1]]
ax[0,0].add_collection(PolyCollection(tri,facecolors='#dae0e4',edgecolors='#a2b0ba',linewidth=.14))
ax[0,0].add_collection(PolyCollection(Q[F[sel]][:,:,[2,1]],facecolors='#d68e66',edgecolors='#a65c45',linewidth=.25,alpha=.52))
ax[0,0].plot(np.r_[X[:,2],X[0,2]],np.r_[X[:,1],X[0,1]],color='#263159',lw=1.4)
ax[0,0].set_xlim(-100,170);ax[0,0].set_ylim(0,475);ax[0,0].set_aspect('equal');ax[0,0].set_xlabel('native Z mm');ax[0,0].set_ylabel('native Y mm');ax[0,0].set_title('Actual outer wall + selected district')
ax[0,1].add_collection(PolyCollection(Q[F[sel]][:,:,[0,1]],facecolors='#d4d8df',edgecolors='#9ba6b4',linewidth=.2,alpha=.42))
bad=(r['thetaStep']*r['directedSign']<=0)
for i in range(len(xy)):
 z=xy[[i,(i+1)%len(xy)]]
 ax[0,1].plot(z[:,0],z[:,1],color='#c75348'if bad[i]else '#256c91',lw=2)
for i,j in hits:
 for k in [i,j]:
  z=xy[[k,(k+1)%len(xy)]];ax[0,1].plot(z[:,0],z[:,1],color='#61165e',lw=3)
ax[0,1].autoscale();ax[0,1].set_aspect('equal');ax[0,1].set_xlabel('native X mm');ax[0,1].set_ylabel('native Y mm');ax[0,1].set_title('Actual ordered rim: 40 reversals, 4 crossings')
ax[0,2].bar(['outer','inner','closing rim'],layers,color=['#5b879c','#dc9766','#6e7187']);ax[0,2].set_ylabel('actual selected source triangles');ax[0,2].set_title('578 T mixes shell layers')
for a,ang in zip(ax[1,:2],[0,90]):
 m=np.array(Image.open(D/'observed'/f'train-{ang:g}.png'));a.imshow(m,cmap='gray');a.set_title(f'Actual isolated native silhouette {ang}°');a.axis('off')
a=ax[1,2];labels=['Authored loops','Actual directed','Simple XY','Toe-local','Separating','Qualified'];values=[q['actualSearchDenominator'],q['actualAllNativeOppositeDirectedLoops'],q['actualSimpleMonotonicXYLoops'],q['actualToeLocalLoops'],q['actualSeparatingLoops'],q['actualQualifiedLoops']]
a.barh(np.arange(len(labels)),values,color=['#5b879c','#5b879c','#739d8a','#cb7864','#cb7864','#cb7864']);a.set_yticks(np.arange(len(labels)),labels);a.invert_yaxis();a.set_xlim(0,165);a.set_title('One predetermined grid-loop search')
for i,v in enumerate(values):a.text(v+2,i,str(v),va='center')
fig.savefig(D/'actual-qualification-board.jpg',dpi=150);plt.close(fig)
(D/'diagnosis.json').write_text(json.dumps({'actualSourceSHA256':S(P0),'actualSelectedOuterInnerClosingT':layers,'actualRimXYProperCrossings':len(hits),'actualRimPolarReverseSteps':int(bad.sum()),'actualOriginalQualificationSHA256':S(D/'qualification.json'),'actualLoopSearchSHA256':S(D/'loop-search-result.json'),'actualBoardSHA256':S(D/'actual-qualification-board.jpg'),'scope':'Original actual source visual; no generated candidate or held.'},indent=2)+'\n')
print('layers',layers,'board',S(D/'actual-qualification-board.jpg'),'diagnosis',S(D/'diagnosis.json'))
