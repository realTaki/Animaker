"""Actual qualified source visible neck skin support, actual native indexed planes, no fitting.
Source-held only evaluated after frozen new GLB.
"""
from profile_base import *
from scipy.ndimage import binary_erosion
from render_views import Camera,raster
from posed_glb import join
import time
T0=time.monotonic();G=json.load(open(D/'candidate-freeze.json'));assert sha(D/'candidate-neck-bridge.glb')==G['candidateSHA256'];C=PosedGLB(D/'candidate-neck-bridge.glb');A=PosedGLB(__import__('os').path.expandvars('${ANIMAKE_MANJU_NECK_ADAPTIVE_WORK}/candidate-neck-bridge.glb'));mods={'old':M,'adaptiveShortDomain':A,'newWideProfile':C};source=pf['actualSourceGauge'];scale=source['pixelsPerM'];axis=source['axisRawX'];top=source['crownRawY']
obs=[r for r in pf['actualAllOuterEdgeObservationRows']if r['newNeckRegionObservation']];assert len(obs)==16
geom={};ctx={}
for k,m in mods.items():
 ps=[p for p in m.parts()if p.name in ('head/0','skin.shared-body-field/0','neck.local-bridge.old-carrier/0')];P,F,_=join(ps);geom[k]=(P,F)
 allps=[p for p in m.parts()if not p.name.startswith('hair.')];P,F,o=join(allps);ctx[k]=(P,F,o,np.array([not p.two_sided for p in allps])[o],[p.name for p in allps])
def plane_section(P,F,y):
 q=P[F];vlist=[]
 for a,b in ((0,1),(1,2),(2,0)):
  v=q[:,a];w=q[:,b];ok=(v[:,1]-y)*(w[:,1]-y)<0;vlist.append(v[ok]+((y-v[ok,1])/(w[ok,1]-v[ok,1]))[:,None]*(w[ok]-v[ok]))
 return np.concatenate(vlist)
rows=[];full={}
for k,(P,F,o,one,names) in ctx.items():
 for f in sorted(set(r['sourceFrame'] for r in obs)):
  rr=next(r for r in obs if r['sourceFrame']==f);c=Camera([0,1.61064,0],800/scale,rr['yawDeg'],0,(800,620));proj=c(P);proj[:,:2]+=[axis-310,top-400];h,_,_=raster(proj,F,(800,620),one);full[k,f]=(h,o,names)
for r in obs:
 row={'sourceFrame':r['sourceFrame'],'split':r['split'],'sourcePixelRow':r['actualPixelRow'],'sourceObservedSkinEdgePixelX':r['actualOuterEdgeX']+.5,'sourceVisibleSkinBackgroundOnly':True,'worldY':r['worldYAtExactPixelCenter'],'yaw':r['yawDeg']};yaw=np.radians(r['yawDeg']);d0=np.array([np.cos(yaw),0,-np.sin(yaw)])
 for name,(P,F) in geom.items():
  q=plane_section(P,F,r['worldYAtExactPixelCenter']);assert len(q)>0;px=axis+scale*float((q@d0).max());h,o,names=full[name,r['sourceFrame']];x=np.flatnonzero(h[r['actualPixelRow']]>=0);assert len(x);ri=int(x[-1]);owner=names[int(o[h[r['actualPixelRow'],ri]])]
  row[name]={'actualLocalSkinSectionRightX':px,'actualSkinSourceEdgeErrorPx':px-row['sourceObservedSkinEdgePixelX'],'ordinaryWholeWithoutHairRightPixelX':ri+.5,'ordinaryWholeEdgeOwner':owner,'ordinaryWholeEdgeErrorPx':(ri+.5)-row['sourceObservedSkinEdgePixelX']}
 rows.append(row)
agg={}
for k in ('fit','historic-held'):
 agg[k]={name:{'actualVisibleSkinSourceMAEPx':float(np.mean([abs(r[name]['actualSkinSourceEdgeErrorPx'])for r in rows if r['split']==k])),'ordinaryContextEdgeMAEPx':float(np.mean([abs(r[name]['ordinaryWholeEdgeErrorPx'])for r in rows if r['split']==k])),'ordinaryContourOwnerSkinCount':sum(r[name]['ordinaryWholeEdgeOwner'] in ('head/0','skin.shared-body-field/0','neck.local-bridge.old-carrier/0')for r in rows if r['split']==k)}for name in mods}
hg=agg['historic-held'];gates={'actualHistoricHeldSkinSupportMAELE3px':hg['newWideProfile']['actualVisibleSkinSourceMAEPx']<=3.,'actualHistoricHeldSkinSupportNoRegressionOver2pxVsAdaptive':hg['newWideProfile']['actualVisibleSkinSourceMAEPx']<=hg['adaptiveShortDomain']['actualVisibleSkinSourceMAEPx']+2.}
rec={'candidateSHA256':sha(D/'candidate-neck-bridge.glb'),'previousAdaptiveSHA256':sha(Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_NECK_ADAPTIVE_WORK}/candidate-neck-bridge.glb'))),'sourceAcquisitionSHA256':pf['sourceAcquisitionSHA256'],'actualFitRows':8,'actualHistoricalHeldRows':8,'allActualSourceRows':rows,'aggregate':agg,'gates':gates,'elapsedSeconds':time.monotonic()-T0,'scope':'Actual source-visible skin-to-background edge only, actual native plane sections of skin/bridge and separate native full-without-hair silhouette ownership (clothes may hide true target). Historically seen source and common approximate gauge; no hidden side/clavicle/rear truth, no postheld fitting.'};(D/'visible-source-evaluation.json').write_text(json.dumps(rec,indent=2)+'\n');print(json.dumps({k:v for k,v in rec.items()if k!='allActualSourceRows'},indent=2))
