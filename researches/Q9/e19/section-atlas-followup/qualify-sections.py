"""Source-visible section atlas qualification: no source-private mesh or held camera.
Actual earlier calibrated visible P/N observations and exact cuff/chart only.
Measure ordered transverse sections from local tangent-projected observations.
"""
from pathlib import Path
import numpy as np,json,hashlib,itertools,time
from scipy.interpolate import PchipInterpolator
D=Path(__file__).parent;O=Path('${ANIMAKE_ANNULUS_STUDY_ROOT}');sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();T=time.monotonic()
q=np.load(O/'common-chart.npz');P=q['P'];F=q['F'];ix=q['ringOffsets'];a=P[:25];b=P[115:]
obs=[np.load(O/'observation'/f'visible-{i}.npz')for i in range(6)];Q=np.vstack([s['P']for s in obs]);N=np.vstack([s['N']for s in obs]);V=np.repeat(np.arange(6),850);assert len(Q)==5100
# Deterministic nonuniform anatomy-aware stations: denser toward proximal underarm.
lim=[a[:,0].max(),b[:,0].min()];xs=lim[0]+(lim[1]-lim[0])*np.array([.09,.22,.42,.64,.83])
assert np.all(np.diff(np.r_[lim[0],xs,lim[1]])>.002)
sections=[];med=[];centers=[];f0=[];n0=[];k0=[];var0=[];view0=[];support0=[]
gates=[]
for i,x in enumerate(xs):
 dx=x-Q[:,0];nyz=N[:,1:];mag=np.sum(nyz**2,1)
 # Physical local section approximation from actual visible native depth+normal tangent;
 # abstain for large axial gap, grazing normals, or extrapolation beyond4mm.
 shift=(-dx*N[:,0]/np.maximum(mag,1e-30))[:,None]*nyz;m=(abs(dx)<=.003)&(mag>=.35**2)&(np.linalg.norm(shift,axis=1)<=.004)
 z=Q[m,1:]+shift[m];nn=nyz[m]/np.sqrt(mag[m])[:,None];v=V[m];ids=np.flatnonzero(m)
 # Center from observed extent, independent per section, not donor hidden skeleton/radial axis.
 center=(np.percentile(z,3,axis=0)+np.percentile(z,97,axis=0))/2;d=z-center;theta=np.mod(np.arctan2(d[:,1],d[:,0]),2*np.pi);rho=np.linalg.norm(d,axis=1)
 # Bin relative to fixed knots centered every15deg (half-bin shift). Source points in cyclic sectors.
 bins=np.mod(np.floor(theta/(2*np.pi)*24+.5),24).astype(int)
 rows=[];rr=[]
 for j in range(24):
  ok=bins==j;count=int(ok.sum());views=len(set(v[ok].tolist()))
  rad=rho[ok];lo,hi=np.percentile(rad,[10,90])if count else [np.nan,np.nan];spread=float((hi-lo)*1000)if count else np.inf
  angular_center=j*2*np.pi/24;unit=np.array([np.cos(angular_center),np.sin(angular_center)])
  agreement=float(np.median(nn[ok]@unit))if count else -1. 
  # Multiple incompatible depths/normal directions are not averaged into invented section.
  good=bool(count>=5 and views>=2 and spread<=4.0 and agreement>=.35 and lo>.005)
  rows.append({'bin':j,'count':count,'views':views,'radialP10P90RangeMm':spread,'medianObservedNormalRadialAgreement':agreement,'radialP10Mm':float(lo*1000)if count else None,'radialP90Mm':float(hi*1000)if count else None,'qualified':good})
  rr.append(float(np.median(rad))if count else np.nan)
 pass0=all(y['qualified']for y in rows);gates.append(pass0);med.append(rr);centers.append(center);f0.append(z);n0.append(nn);k0.append(theta);var0.append(rho);view0.append(v);support0.append(ids)
 sections.append({'section':i+1,'axialLocalM':float(x),'actualSourceVisibleSectionProjectedSamples':len(z),'actualCenterYZLocalMm':(center*1000).tolist(),'actualMinMaxObservedYzLocalMm':[np.min(z,0).tolist(),np.max(z,0).tolist()],'qualifiedBins24':sum(y['qualified']for y in rows),'totalBins24':24,'all24Pass':pass0,'rows':rows})
med=np.array(med);centers=np.array(centers)
# True 4 source-observed quadrant rails, derive arc fractions from fixed positive measured section knots.
th=np.arange(24)*2*np.pi/24;dense=np.linspace(0,2*np.pi,721);curves=[];frac=[]
if all(gates):
 for c,r in zip(centers,med):
  spline=PchipInterpolator(np.r_[th,2*np.pi],np.r_[r,r[0]])
  rho=spline(dense);xy=c+rho[:,None]*np.c_[np.cos(dense),np.sin(dense)]
  ar=np.r_[0,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
  assert np.all(np.diff(ar)>0)and rho.min()>.005
  ln=[ar[(j+1)*180]-ar[j*180]for j in range(4)];frac.append(np.array(ln)/sum(ln));curves.append((xy,ar))
 # Pick a single shared angular-panel sampling density by actual mean observed length,
 # constrained 3..6 vertices per quadrant, total18, deterministic minimal error.
 mean=np.mean(frac,axis=0)*18
 opts=[u for u in itertools.product(range(3,7),repeat=4)if sum(u)==18];best=min(opts,key=lambda u:(float(np.square(np.asarray(u)-mean).sum()),u))
 angles=[]
 for xy,ar in curves:
  v=[];rails=[]
  for j,m in enumerate(best):
   sel=np.linspace(ar[j*180],ar[(j+1)*180],m,endpoint=False);v.extend(np.interp(sel,ar,dense));rails.append(xy[j*180].tolist())
  angles.append(v)
  assert len(v)==18 and np.all(np.diff(v)>0)
 out0={'sections':sections,'all5x24ObservedBinsPass':True,'actualPanelCounts':list(best),'actualMeanPanelArcFractions':(mean/18).tolist(),'actualSourceSupportProjectedSamples':sum(len(z)for z in f0),'actualSectionXLocalMm':(xs*1000).tolist(),'actualAxialMinSeparationFromBothNativeRimsMm':float(np.min(np.diff(np.r_[lim[0],xs,lim[1]]))*1000),'sourceScope':'All five actual planar section windows derive from visible six-view depth/normal oracle, source sections tangent projection ≤3mm axial and ≤4mm transverse, no hidden geometry. Exact original cuffs remain nonplanar ordered arcs. Actual rings use independently measured center and positive local directed 4-quadrant section profiles, common18 stations and known native skin/topology. No fit/held/native truth read.'}
 np.savez_compressed(D/'section-observation-private.npz',stations=xs,centers=centers,medianRho=med,angles=np.asarray(angles),panelCounts=np.asarray(best),theta=np.concatenate(k0),rho=np.concatenate(var0),YZ=np.vstack(f0),normalYZ=np.vstack(n0),viewIDs=np.concatenate(view0),rawObsRows=np.concatenate(support0),offsets=np.r_[0,np.cumsum([len(z)for z in f0])])
 out0['qualObservationSHA']=sha(D/'section-observation-private.npz')
else:out0={'sections':sections,'all5x24ObservedBinsPass':False,'sourceScope':'Abstain no complete measured section ring support. No candidate.'}
out0.update({'priorCommonChartSHA':sha(O/'common-chart.npz'),'priorObservationPacketSHA':sha(O/'observation/packet.json'),'actualElapsedSeconds':time.monotonic()-T})
(D/'section-qualification.json').write_text(json.dumps(out0,indent=2)+'\n')
print(json.dumps({k:v for k,v in out0.items()if k!='sections'},indent=2))
for x in sections:print('section',x['section'],x['qualifiedBins24'],'samples',x['actualSourceVisibleSectionProjectedSamples'],'min count',min(y['count']for y in x['rows']),'max inner range mm',max(y['radialP10P90RangeMm']for y in x['rows']),'min normal',min(y['medianObservedNormalRadialAgreement']for y in x['rows']))
