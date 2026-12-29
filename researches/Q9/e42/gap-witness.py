"""Already-evaluated maximum original paired gap; actual native local grid views, no re-fit."""
from owner_source import *
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
g=json.load(open(D/'geometry-result.json'));best=None
for h in g['actualRows']:
 for n in NAMES:
    f=D/'private-geometry'/f'{h["case"]["id"]}-{n[:-2]}.npz';assert S(f)==g['actualPrivateWitnessSHA256'][f.name]
    v=np.load(f);a=v['actualSourcePairedGapMm'];i=int(np.argmax(a));val=float(a[i])
    if best is None or val>best[0]:best=(val,h['case'],n,i,float(v['actualBPairedGapMm'][i]))
val,c,n,i,bg=best;a,p=get_source();m=PosedGLB(D/'candidate.glb');A=p.parts(only=[n],clip=c['clip'],time=c['time'])[0];B=m.parts(only=[n],clip=c['clip'],time=c['time'])[0];assert np.array_equal(A.triangles,B.triangles)and np.array_equal(A.points[:K],B.points[:K])
assert abs(np.linalg.norm(A.points[i]-A.points[i+K])*1000-val)<=1e-9 and abs(np.linalg.norm(B.points[i]-B.points[i+K])*1000-bg)<=1e-9
row,col=divmod(i,W);rr=[x for x in range(max(0,row-1),min(M+1,row+2))];cc=[x for x in range(max(0,col-1),min(N+1,col+2))];ids=np.array([j*W+k for j in rr for k in cc],int);select=np.isin(A.triangles,ids).all(1)|np.isin(A.triangles,ids+K).all(1);F=A.triangles[select]
# Actual native 3x3 or boundary patch, triangles exactly unchanged by the method.
q=np.concatenate([A.points[ids],A.points[ids+K],B.points[ids],B.points[ids+K]])*1000;origin=A.points[i]*1000;lim=max(np.abs(q-origin).max(),2)*1.07
fig=plt.figure(figsize=(10,5.1),layout='constrained')
for j,(s,title)in enumerate([(A,'A original weights'),(B,'B paired exterior weights')]):
 ax=fig.add_subplot(1,2,j+1,projection='3d');P=s.points*1000-origin;outer=F[(F<K).all(1)];inner=F[(F>=K).all(1)]
 for face,color in [(outer,'#5b96ac'),(inner,'#d9a467')]:ax.add_collection3d(Poly3DCollection(P[face],facecolor=color,edgecolor='#38414b',alpha=.55,linewidth=.7))
 ax.scatter(*P[i],color='#28798b',s=45);ax.scatter(*P[i+K],color='#d86b30',s=45);ax.plot(*P[[i,i+K]].T,'--',color='#b7403b',lw=2.4)
 ax.set(xlim=(-lim,lim),ylim=(-lim,lim),zlim=(-lim,lim),xlabel='x mm',ylabel='y mm',zlabel='z mm',title=title);ax.set_box_aspect((1,1,1));ax.view_init(25,38)
fig.suptitle(f'Actual native {n[:-2]}, {c["id"]}: original pair ID {i}, gap {val:.3f} → {bg:.3f} mm\nBlue: unchanged exterior; gold: inner. Same actual native triangles and same view.')
fig.savefig(D/'actual-paired-owner-gap-witness.png',dpi=170);plt.close(fig)
out={'scope':'Actual previously held maximum original material pair separation, direct source and candidate readback only. Original same native outer vertex, exact same native I and both actual small wall patches; figure diagnostic not generated geometry or new score.','actualCase':c,'actualShell':n,'actualPhysicalPairedID':i,'actualNativeRowColumn':[row,col],'actualOriginalGapMm':val,'actualResultGapMm':bg,'actualExteriorSameWorldVertexExact':True,'actualInnerWorldDisplacementMm':float(np.linalg.norm(B.points[i+K]-A.points[i+K])*1000),'actualTrueNominalRawThicknessMm':float(np.linalg.norm(a.array(part(a,p,n)['primitive']['attributes']['POSITION'])[i].astype(float)-a.array(part(a,p,n)['primitive']['attributes']['POSITION'])[i+K].astype(float))*1000),'actualExistingOriginalExteriorWallNativePatchTriangles':int(np.sum((F<K).all(1))),'actualExistingOriginalInnerWallNativePatchTriangles':int(np.sum((F>=K).all(1)))}
(D/'gap-witness.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
