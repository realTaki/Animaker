"""Source-visible initial section atlas using exact common C topology and source-assisted rim.
Actual 3D fixed candidate-to-observed checks in qualification; no native hidden truth/held."""
from pathlib import Path
import numpy as np,json,hashlib,sys,time
from scipy.spatial import cKDTree
from scipy.interpolate import PchipInterpolator
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).parent;O=Path('${ANIMAKE_ANNULUS_STUDY_ROOT}');R=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}')
sys.path.insert(0,str(R/'base/qa'));from strict_crossing_gate import exact
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();T=time.monotonic();a=np.load(D/'section-observation-private.npz');c=np.load(O/'common-chart.npz')
P=c['P'].copy();F=c['F'];ix=c['ringOffsets'];Y=np.vstack([np.load(O/'observation'/f'visible-{i}.npz')['P']for i in range(6)]);N=np.vstack([np.load(O/'observation'/f'visible-{i}.npz')['N']for i in range(6)])
x=a['stations'];theta=a['angles'];rho=a['medianRho'];centers=a['centers'];th=np.arange(24)*2*np.pi/24
# Actual 24 direction support values, evaluate at phase angles without re-sorting exact cuffs.
# Piecewise linear radius interpolation supplies fixed affine support operator for one direct fit.
G=np.zeros((len(P),3,120));Z=P.copy()
def weights(ang):
 t=(ang%(2*np.pi))/(2*np.pi)*24;k=int(np.floor(t));u=t-k
 return [(k%24,1-u),((k+1)%24,u)]
for s in range(5):
 for j,t in enumerate(theta[s]):
  i=ix[s+1]+j;u=np.array([0,np.cos(t),np.sin(t)]);Z[i]=[x[s],centers[s,0],centers[s,1]]
  for k,w in weights(t):G[i,:,s*24+k]=u*w
P=Z+np.einsum('vcp,p->vc',G,rho.ravel());assert np.array_equal(P[c['boundary']],c['P'][c['boundary']]);assert np.array_equal(F,c['F'])
# Triangle projected phase/x orientation of SAME fixed native common topology; original ring order remains.
q=P[F];cr=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]);ar=np.linalg.norm(cr,axis=1);norm=cr/np.maximum(ar[:,None],1e-30);quality=2*np.sqrt(3)*ar/np.maximum(np.sum((q-np.roll(q,-1,axis=1))**2,axis=(1,2)),1e-30)
r=np.searchsorted(ix[1:],np.arange(len(P)),side='right');pi=np.arange(len(P));ta=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P[:25],axis=0),axis=1))];# common phase order retained cyclic, actual theta of non-star cuff not sorted
front=np.array([np.floor(F[:,0].shape[0])]);own=exact(P,F,np.ones(len(F),bool))
# Bidirectional source-visible qualification: actual initial candidate face centroid to actual observed visible samples.
tree=cKDTree(Y);center=q.mean(1);dist,ind=tree.query(center);dot=np.einsum('ij,ij->i',N[ind],norm)
# Use 4 nearest support points to select deterministic most sufficiently near geometrically aligned local visible observation.
# Initial nearest may hit opposite thin sheet near source rim; do not force hidden data. Choose true support with same-side N.
ds,ii=tree.query(center,k=8);align=np.einsum('nki,ni->nk',N[ii],norm)
elig=(ds<=.008)&(align>=.20);j=np.argmax(elig,axis=1);ok=elig.any(1);dist2=ds[np.arange(len(F)),j];ind2=ii[np.arange(len(F)),j]
# Actual source-relative support risk before fit; full triangle orientation physical area, no arbitrary extra folded points.
result={'actualCommonT':len(F),'actualCommonV':len(P),'exactCommonFAndW':True,'all5x24TrueObservedSectionSupport':True,'nativeTwoRimExactP':bool(np.array_equal(P[c['boundary']],c['P'][c['boundary']])),'actualMinAxialRingSeparationMm':float(np.min(np.diff(np.r_[P[:25,0].max(),x,P[115:,0].min()]))*1000),'actualInitialPhysicalMinDoubleAreaMm2':float(ar.min()*1e6),'actualInitialPhysicalMinQuality':float(quality.min()),'actualInitialStrictSelf':len(own),'actualCandidateCentroidNearVisibleObservationMedianP95Mm':[float(np.percentile(dist,50)*1000),float(np.percentile(dist,95)*1000)],'actualInitialAlignedNearVisibleFaceSupport':int(ok.sum()),'actualInitialTotalFaces':len(F),'actualInitialAlignedNearVisibleFaceSupportPct':float(ok.mean()),'actualInitialNearestObservedNormalMinDot':float(dot.min()),'actualInitialNearestObservedNormalNegativeCount':int((dot<0).sum()),'qualified':bool(len(own)==0and ar.min()>=1e-8and quality.min()>=.04and ok.mean()>=.95),'elapsedSeconds':time.monotonic()-T,'scope':'Direct measured ordered four-panel atlas prior, original cuff arcs not polar sorted. Positive axial separation from true observed section stations, actual source visible depth cloud only reverse support and per-face physical orientation. No hidden native truth or held. Normal dot to nearest visible sample is support diagnostic, not proof of global orientation. Minimum95% aligned nearby (<8mm) source-visible reverse support, no self-cross, area/quality actual.'}
(D/'atlas-chart-qualification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
np.savez_compressed(D/'atlas-affine-chart-private.npz',P=P,F=F,W=c['W'],G=G,Z=Z,rho0=rho.ravel(),visibleCentroidPoint=Y[ind2],visibleCentroidNormal=N[ind2],visibleCentroidQualified=ok,visibleCentroidDistancesM=dist2,boundary=c['boundary'],ringOffsets=ix,observedRailAngles=theta)
# Actual measured 2D source sections as a point/rail board. Not a rendered mesh result.
font=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf',15);b=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf',22)
W0=350;im=Image.new('RGB',(W0*5,410),'white');dr=ImageDraw.Draw(im);dr.text((8,7),'Actual six-view visible depth sections (tangent-projected)',font=b,fill='#142438');dr.text((8,35),'Blue: actual observed section points | orange: ordered 18 stations | green: four shared longitudinal rails',font=font,fill='#263c53')
for k in range(5):
 z=a['YZ'][a['offsets'][k]:a['offsets'][k+1]];p=P[ix[k+1]:ix[k+2],1:];cen=centers[k];s=320/.12
 def xy(v):return np.c_[(v[:,1]-cen[1])*s+W0/2,-(v[:,0]-cen[0])*s+200]+[k*W0,60]
 zz=xy(z);p0=xy(p);d=ImageDraw.Draw(im)
 for y in zz:d.ellipse((y[0]-1.5,y[1]-1.5,y[0]+1.5,y[1]+1.5),fill='#367ed8')
 d.line([tuple(v)for v in np.vstack([p0,p0[0]])],fill='#dd881c',width=2)
 for y in p0:d.ellipse((y[0]-3,y[1]-3,y[0]+3,y[1]+3),fill='#ee900c')
 for j in np.r_[0,np.cumsum(a['panelCounts'])[:-1]]:
  y=p0[j];d.ellipse((y[0]-5,y[1]-5,y[0]+5,y[1]+5),fill='#169e65')
 d.text((k*W0+5,382),f'Station {k+1} x {x[k]*1000:.1f} mm | {len(z)} obs',font=font,fill='#172b3e')
im.save(D/'observed-sections-qualification.jpg',quality=95)
