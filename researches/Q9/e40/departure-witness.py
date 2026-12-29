"""Diagnostic readback of largest already-scored actual paired cell departure, no change to held score."""
from source import *
from geometry import dep
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
if __name__=='__main__':
 g=json.load(open(D/'geometry-result.json'));rec=json.load(open(D/'candidate-receipt.json'));assert g['actualCandidateReceiptSHA256']==S(D/'candidate-receipt.json')
 x=max(((v['arms']['B']['actualPeakCorrespondedParametricSurfaceDeviationMm']['max'],h['actualCase'],n)for h in g['heldRows']for n,v in h['shells'].items()),key=lambda x:x[0]);maximum,ca,n=x
 a,p=get_source();z=part(a,p,n);p0=p.parts(only=[n],clip=ca['clip'],time=ca['time'])[0];cb=PosedGLB(D/'candidates/B.glb').parts(only=[n],clip=ca['clip'],time=ca['time'])[0]
 assert np.array_equal(p0.points,cb.points)
 e=dep(p0.points,z,rec['arms']['B']['shells'][n]);w,i=np.unravel_index(np.argmax(e),e.shape);assert e[w,i]==maximum
 v=p0.points[quad_ids()[i]+w*K];src=p0.triangles[w*T+2*i:w*T+2*i+2];cand=cb.triangles[w*T+2*i:w*T+2*i+2];ids=quad_ids()[i]+w*K
 inv={int(k):j for j,k in enumerate(ids)}
 sf=np.array([[inv[int(k)]for k in face]for face in src]);bf=np.array([[inv[int(k)]for k in face]for face in cand]);o=(v[1]+v[2])/2;b=(v[0]+v[3])/2
 assert np.linalg.norm(o-b)*1000==maximum
 sm=cell_measures(p0.points,p0.triangles);bm=cell_measures(cb.points,cb.triangles)
 result={'scope':'Actual largest already-scored B surface correspondence departure, exact frozen source/candidate readback single held cell; not new fitting/eval. Common square parameter center on each different native diagonal has 12mm actual separation even with P exact. Projected 3D diagnostic uses exact original candidate native P/I; no generated model.','actualCase':ca,'actualOriginalNativeShell':n,'actualWall':['outer','inner'][w],'actualOriginalPhysicalCellID':int(i),'actualOriginalCellGridRowCol':[int(i//N),int(i%N)],'actualNativeCornerIDs':ids.tolist(),'actualOriginalTriangles':src.tolist(),'actualBTriangles':cand.tolist(),'nativeSourceCandidateWorldVertexBytesExact':True,'actualLargestCommonParametricSurfaceDepartureMm':float(maximum),'actualOriginalHingeDegrees':float(sm['turn'][w,i]),'actualBHingeDegrees':float(bm['turn'][w,i]),'actualOriginalMinQuality':float(sm['q'][w,i].min()),'actualBMinQuality':float(bm['q'][w,i].min()),'actualOriginalSignedGapFacingMm':(sm['signed'][w,i]*1000).tolist(),'actualBSignedGapFacingMm':(bm['signed'][w,i]*1000).tolist(),'actualOriginalSurfaceCenterSHA256':digest(o),'actualBSurfaceCenterSHA256':digest(b)}
 (D/'departure-witness.json').write_text(json.dumps(result,indent=2)+'\n')
 p=(v-v.mean(0))*1000;oo=(o-v.mean(0))*1000;bb=(b-v.mean(0))*1000;lim=max(np.ptp(p,axis=0))*.65
 fig=plt.figure(figsize=(9,5.2),layout='constrained')
 for j,(title,f,center)in enumerate([('Original native diagonal',sf,oo),('B native diagonal (same corners)',bf,bb)]):
    ax=fig.add_subplot(1,2,j+1,projection='3d')
    ax.add_collection3d(Poly3DCollection(p[f],facecolors=['#7699b8','#93b7c7'],edgecolor='#222831',alpha=.64,linewidth=.9))
    ax.scatter(*p.T,color='#232831',s=23);ax.scatter(*oo,color='#d34d38',s=55,label='original square center');ax.scatter(*bb,color='#189e8d',s=55,label='B square center')
    ax.plot(*np.stack([oo,bb]).T,color='#cc4237',ls='--',lw=2)
    ax.set(xlim=(-lim,lim),ylim=(-lim,lim),zlim=(-lim,lim),xlabel='x mm',ylabel='y mm',zlabel='z mm',title=title);ax.set_box_aspect((1,1,1));ax.view_init(20,35)
 fig.suptitle(f'Actual {n[:-2]}, {ca["id"]}, {result["actualWall"]} cell {i}: {maximum:.3f} mm surface-center departure.\nNeither arm moved a vertex; both original native triangles plotted at same scale/view.')
 fig.savefig(D/'actual-native-diagonal-departure.png',dpi=170);plt.close(fig)
 print(json.dumps(result,indent=2))
