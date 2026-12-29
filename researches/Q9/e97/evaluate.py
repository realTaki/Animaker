"""First locked actual native and same-source physical/visual assessment of each branch."""
from pathlib import Path
import sys,ctypes,time
from source import *
D=Path(__file__).resolve().parent
from export import ilock
from strict_crossing_gate import exact
lib=Path('ANIMAKE_LOCAL_PATHS/e97/p020')
L=ctypes.CDLL(str(lib));raster=L.raster;raster.restype=None
def canon(x,dtype):return np.ascontiguousarray(x,dtype=dtype)
def ptr(a):assert a.flags.c_contiguous;return ctypes.c_void_p(a.ctypes.data)
def normal(v):
 length=np.linalg.norm(v,axis=1);return np.divide(v,length[:,None],out=np.zeros_like(v),where=length[:,None]>1e-15),length
def num(v):
 a=np.asarray(v,float);assert len(a)>0 and np.isfinite(a).all()
 return {'RMS':float(np.sqrt(np.mean(a*a))),'P95':float(np.percentile(a,95)),'max':float(a.max()),'MAE':float(abs(a).mean())}
def rot(axis,d):
 ang=np.deg2rad(d);s=np.sin(ang);c=np.cos(ang)
 return {'x':np.array([[1,0,0],[0,c,-s],[0,s,c]]),'y':np.array([[c,0,s],[0,1,0],[-s,0,c]]),'z':np.array([[c,-s,0],[s,c,0],[0,0,1]])}[axis]
def turns(c):
 out={}
 for k,seq in c['turns'].items():
  M=np.eye(3)
  for a,d in seq:M=M@rot(a,d)
  out[k]=M
 return out
def geom(P,F,eps):
 T=P[F];cr=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]);N,ar=normal(cr);return N,ar,set(np.flatnonzero(ar<=eps).astype(int).tolist())
def strict(P,F):
 p=exact(P,F,np.ones(len(F),bool));s={tuple(map(int,x))for x in p};assert len(s)==len(p);return s
def pairarr(s):return np.asarray(sorted(s),'<i8').reshape(-1,2)
def depths(P,F,owner,c,config):
 s=config['resolution'];ax=prior.camera_axes(c['yaw'],c['pitch']);q=(P-np.asarray(config['cameraTarget']))@ax.T;span=config['cameraSpanM']
 pp=canon(np.stack([s/2+q[:,0]*s/span,s/2-q[:,1]*s/span,q[:,2]],axis=1),'<f8');tri=P[F];fn,ar=normal(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]));N=np.zeros_like(P)
 for i in range(3):np.add.at(N,F[:,i],fn*ar[:,None])
 N,_=normal(N);nc=canon(N@ax.T,'<f8');fc=canon(fn@ax.T,'<f8');F0=canon(F,'<i4');own=canon(owner,'<i4');light=canon([-.4,.65,.65],'<f8')
 depth=np.full((s,s),-np.inf,'<f8');ids=np.zeros((s,s),'<i4');face=np.full((s,s),-1,'<i4');sm=np.full((s,s),246,'u1');flat=sm.copy();wire=sm.copy()
 raster(ctypes.c_int(s),ptr(pp),ptr(nc),ptr(fc),ptr(F0),ctypes.c_int(len(F0)),ptr(own),ptr(light),ctypes.c_double(.53),ctypes.c_double(.47),ctypes.c_double(.72),ctypes.c_double(.65),ptr(depth),ptr(ids),ptr(face),ptr(sm),ptr(flat),ptr(wire))
 return {'depth':depth,'owner':ids,'face':face,'clay':sm,'wire':wire}
def imetric(a,b):
 m=a['mask'][...,0]>127;n=b['mask'][...,0]>127;assert m.any() and n.any() and (m&n).any()
 d=abs(a['color'][...,:3].astype(float)-b['color'][...,:3].astype(float))
 return {'actualFullCropMaskIoU':float((m&n).sum()/(m|n).sum()),'actualCommonStockRGBMAE255':float(d[m&n].mean()),'sourceVisiblePixels':int(m.sum()),'candidateVisiblePixels':int(n.sum())}
def local_metric(a,b):
 m=a['owner']==1;n=b['owner']==1;assert m.any()and n.any()and(m&n).any()
 e=abs(a['depth'][m&n]-b['depth'][m&n])*1000
 return {'actualLocalVisibleOwnerMaskIoU':float((m&n).sum()/(m|n).sum()),'actualCommonFirstHitDepthAbsMm':num(e),'actualSourceLocalVisiblePixels':int(m.sum()),'actualCandidateLocalVisiblePixels':int(n.sum()),'actualVisibleCommonPixels':int((m&n).sum())}
def passerr(a,th,rms,p95,max0):return a['RMS']<=th[rms]and a['P95']<=th[p95]and a['max']<=th[max0]
if __name__=='__main__':
 for key in ('prereg.sha256','geometry-freeze.sha256','candidate-freeze.sha256','run-dependencies.sha256'):ilock(key)
 t=time.perf_counter();C=J(D/'held-config.json');th=C['thresholds'];stock=J(D/'held-render/receipt.json');cand=J(D/'candidate-receipt.json');rdir=D/'held-render';features=np.load(D/'private-source/source.npz');V=features['localToPhysical'];I=features['localF'];sel=features['originalFaceIDs'];rim=features['rim'];unknown=features['interior'];assert len(unknown)==85;fit=J(D/'fit-output/profile-fit-receipt.json');geo=J(D/'fit-output/geometry-receipt.json')
 p,z,X,P,F,n,L,j=source();src=s61.paths('PC')['native'];models={'source':p,**{a:s61.PosedGLB(D/'candidates'/f'{a}.glb')for a in ('A','B')}}
 keys={x['id']:x for x in stock['records']};assert len(keys)==len(stock['records'])==18;assert set(keys)==set(stock['actualFrameNPZSHA256'])
 for k,h in stock['actualFrameNPZSHA256'].items():assert S(rdir/f'{k}.npz')==h
 assert all(S(rdir/(k+'-loaded-W.bin'))==h for k,h in stock['actualLoadedWeightSHA256'].items())
 assert stock['inputSHA256']['source']==S(src)
 orig=stock['roles']['source'];readback={}
 for arm,m in models.items():
  rr=stock['roles'][arm];assert len(rr['actualMorphNames'])==98 and rr['actualT']==len(F)
  attrs={k:v for k,v in rr['actualAttributes'].items()if k not in ('position','normal')};attrs0={k:v for k,v in orig['actualAttributes'].items()if k not in ('position','normal')}
  ok=all(rr[k]==orig[k]for k in orig if k not in ('actualAttributes',))and attrs==attrs0
  nativeExact=arm=='source' or rr['actualAttributes']['position']['sha256']==cand['arms'][arm]['actualPHash'] and rr['actualAttributes']['normal']['sha256']==cand['arms'][arm]['actualNHash']
  readback[arm]={'actualOtherNativeStockMetadataAttrsMorphsIndexExact':ok,'actualStockPAndNBytesMatchActualGLB':nativeExact}
  if arm!='source':assert stock['inputSHA256'][arm]==cand['arms'][arm]['candidateSHA256']
 raw={}
 for arm,m in models.items():
  P0=m.array(z['pr']['attributes']['POSITION'])[z['first']][V];err=np.linalg.norm(P0-X[V],axis=1)*1000;raw[arm]={'actual85RadialUnknownRawSameIndexErrorMm':num(err[unknown]),'actualFullLocalRawErrorMm':num(err),'actualRimMaxErrorMm':float(err[rim].max())}
 edge=defaultdict(list);selset=set(sel.tolist())
 for i,tr in enumerate(F):
  for x,y in zip(tr,np.roll(tr,-1)):edge[tuple(sorted((int(x),int(y))))].append(i)
 seam=np.asarray([v for k,v in sorted(edge.items())if len(v)==2 and (v[0]in selset)!=(v[1]in selset)],int);assert len(seam)==43
 owner=np.full(len(F),2,'<i4');owner[sel]=1
 O=D/'private-evaluation';O.mkdir(exist_ok=False);memo={};cases=[]
 for c in C['cases']:
  acts={};st={}
  for arm,m in models.items():
   key=f'{arm}-{c["id"]}';rec=keys[key];assert rec['sourceCase']==c and rec['actualCamera']==keys['source-'+c['id']]['actualCamera']
   aa=np.load(rdir/f'{key}.npz');a={k:aa[k]for k in aa.files};aa.close();assert digest(a['world'].astype('<f4'))==rec['actualNativeWorldFloat32SHA256'];st[arm]=a
   pose=m.parts(turn=turns(c));assert len(pose)==1 and np.array_equal(pose[0].triangles,z['rawI']);rw=pose[0].points;pp=rw[z['first']];assert np.isfinite(rw).all()
   d0=num(np.linalg.norm(rw-a['world'].astype(float),axis=1)*1000);dup=float(np.linalg.norm(rw-pp[z['inv']],axis=1).max());hn=digest(pp.astype('<f8'));cachekey=(arm,hn);fromcache=cachekey in memo
   if fromcache:N,area,dg,ps=memo[cachekey]
   else:
    N,area,dg=geom(pp,F,th['degenerateTwiceAreaM2']);ps=strict(pp,F);memo[cachekey]=(N,area,dg,ps)
   valid=(area[seam]>th['degenerateTwiceAreaM2']).all(1);angles=np.rad2deg(np.arccos(np.clip((N[seam[:,0]]*N[seam[:,1]]).sum(1),-1,1)));angles[~valid]=180
   im=depths(pp,F,owner,c,C);path=O/f'{key}.npz';np.savez_compressed(path,worldRaw=rw,worldPhysical=pp,strictPairs=pairarr(ps),degenerateFaces=np.asarray(sorted(dg),'<i8'),localDepth=im['depth'],localOwner=im['owner'],clay=im['clay'],wire=im['wire'],face=im['face'])
   acts[arm]={'P':pp,'rw':rw,'N':N,'area':area,'dg':dg,'ps':ps,'angle':angles,'im':im,'receipt':{'actualPhysicalWorldSHA256':hn,'actualDirectVsStockWorldErrorMm':d0,'actualPhysicalDupMaxM':dup,'actualSourceOrCandidateStrictPairCount':len(ps),'actualStrictPairSHA256':digest(pairarr(ps)),'actualDegenerateCount':len(dg),'actualDegenerateIDsSHA256':digest(np.asarray(sorted(dg),'<i8')),'actualSourceOrCandidateSeamTurnDeg':num(angles),'actualGeometryMemoReused':fromcache,'actualPrivateEvidenceSHA256':S(path)}}
  base=acts['source'];rows={}
  for arm,a in acts.items():
   k=a['receipt'];pr=np.linalg.norm(a['P'][V]-base['P'][V],axis=1)*1000;legal=base['area'][sel]>th['degenerateTwiceAreaM2'];srcsel=sel[legal]
   ratio=a['area'][srcsel]/base['area'][srcsel];dots=(a['N'][srcsel]*base['N'][srcsel]).sum(1)
   add=a['ps']-base['ps'];deg=a['dg']-base['dg'];k.update(actualLocalPhysicalWorldErrorMm=num(pr),actualLocalSourceFaceAreaRatioMin=float(ratio.min()),actualLocalSourceFaceAreaRatioMax=float(ratio.max()),actualSourceLocalExcludedDegenerateCount=int((~legal).sum()),actualLocalFacingReversedCount=int((dots<0).sum()),actualLocalTrueSourceFacetNormalAngleDeg=num(np.rad2deg(np.arccos(np.clip(dots,-1,1)))),actualNewSourceRelativeStrictPairCount=len(add),actualFirstNewOriginalFacePairs=sorted(add)[:32],actualLostSourceRelativeStrictPairs=len(base['ps']-a['ps']),actualNewDegenerateFaceCount=len(deg),actualFirstNewDegenerateFaceIDs=sorted(deg)[:32],actualSeamMaxPositiveSourceRelativeIncreaseDeg=float(np.maximum(a['angle']-base['angle'],0).max()),actualLocalVisible=local_metric(base['im'],a['im']),actualStock=imetric(st['source'],st[arm]));rows[arm]=k
  cases.append({'case':c,'arms':rows});print(c['id'],[(a,round(rows[a]['actualLocalPhysicalWorldErrorMm']['RMS'],3),rows[a]['actualNewSourceRelativeStrictPairCount'],rows[a]['actualLocalFacingReversedCount'])for a in ('A','B')],flush=True)
 out={}
 for arm in ('A','B'):
  po=[z['arms'][arm]for z in cases];so=[z['arms']['source']for z in cases];c0=cand['arms'][arm]
  checks={'G1_source_identity_hard_rim_and_existing_field':all(c0[k]for k in ('actualOriginalAllOtherRawViewBytesExact','actualOriginalOtherDecodedAccessorsExact','actualOriginalJSONExactExceptPositionBounds','actualNativeOutsidePExact','actualNativeOutsideNExact','actualExactRimRawP'))and c0['actualHardConstraintRawMaxMm']<=th['knownHardRimMaxMm']and c0['actualPinnedExistingSamplerParityMaxM']<=1e-9 and c0['actualPinnedFigureParityMaxMismatchM']<=1e-9 and all(readback[arm].values()),
          'G2_valid_same_observed_support_fit':fit['arms'][arm]['qualified']and geo['arms'][arm]['qualified'] and fit['arms'][arm]['allSupportRMSMm']<=th['trainSupportRMSMm']and fit['arms'][arm]['allSupportMaxMm']<=th['trainSupportMaxMm'],
          'G3_unknown_radial_and_held_local_shape':passerr(raw[arm]['actual85RadialUnknownRawSameIndexErrorMm'],th,'rawRadialUnknownRMSMm','rawRadialUnknownP95Mm','rawRadialUnknownMaxMm')and all(passerr(z['actualLocalPhysicalWorldErrorMm'],th,'heldLocalWorldRMSMm','heldLocalWorldP95Mm','heldLocalWorldMaxMm')for z in po),
          'G4_source_local_facet_normal_area_facing_dup':all(z['actualLocalSourceFaceAreaRatioMin']>=th['localAreaRatioMin']and z['actualLocalSourceFaceAreaRatioMax']<=th['localAreaRatioMax']and z['actualLocalTrueSourceFacetNormalAngleDeg']['P95']<=th['localFaceNormalP95MaxDeg']and z['actualLocalTrueSourceFacetNormalAngleDeg']['max']<=th['localFaceNormalMaxDeg']and z['actualLocalFacingReversedCount']<=th['newSourceFacingReversedCount']and z['actualPhysicalDupMaxM']<=th['rawPhysicalDuplicateMaxM']and z['actualNewDegenerateFaceCount']<=th['newDegenerateCount']for z in po),
          'G5_true_full_context_seam_geometric_turn':all(z['actualSourceOrCandidateSeamTurnDeg']['P95']<=th['seamP95MaxDeg']and z['actualSourceOrCandidateSeamTurnDeg']['max']<=th['seamMaxDeg']and z['actualSourceOrCandidateSeamTurnDeg']['P95']-o['actualSourceOrCandidateSeamTurnDeg']['P95']<=th['seamSourceRelativeP95IncreaseMaxDeg']and z['actualSeamMaxPositiveSourceRelativeIncreaseDeg']<=th['seamPerEdgeIncreaseMaxDeg']for z,o in zip(po,so)),
          'G6_full_source_relative_strict_and_degen':all(z['actualNewSourceRelativeStrictPairCount']<=th['newStrictPairCount']and z['actualNewDegenerateFaceCount']<=th['newDegenerateCount']for z in po),
          'G7_actual_unseen_local_mask_depth':all(z['actualLocalVisible']['actualLocalVisibleOwnerMaskIoU']>=th['minLocalVisibleMaskIoU']and z['actualLocalVisible']['actualCommonFirstHitDepthAbsMm']['MAE']<=th['maxLocalDepthMAEMm']and z['actualLocalVisible']['actualCommonFirstHitDepthAbsMm']['P95']<=th['maxLocalDepthP95AbsMm']for z in po),
          'G8_stock_actual_mask_color_native_readback':all(z['actualStock']['actualFullCropMaskIoU']>=th['minStockMaskIoU']and z['actualStock']['actualCommonStockRGBMAE255']<=th['maxStockCommonRGBMAE255']for z in po)and all(z['actualDirectVsStockWorldErrorMm']['max']<=th['directVsStockMaxMm']for z in po+so)}
  out[arm]={'gates':checks,'strictPass':all(checks.values()),'actual85UnknownRadialRawRMSMm':raw[arm]['actual85RadialUnknownRawSameIndexErrorMm']['RMS'],'actualWorstCaseHeldLocalRMSMm':max(z['actualLocalPhysicalWorldErrorMm']['RMS']for z in po),'actualWorstSeamP95Deg':max(z['actualSourceOrCandidateSeamTurnDeg']['P95']for z in po),'actualWorstLocalDepthMAEMm':max(z['actualLocalVisible']['actualCommonFirstHitDepthAbsMm']['MAE']for z in po),'actualMinLocalMaskIoU':min(z['actualLocalVisible']['actualLocalVisibleOwnerMaskIoU']for z in po),'actualNewStrictPairOccurrences':sum(z['actualNewSourceRelativeStrictPairCount']for z in po),'actualNewDegenerateOccurrences':sum(z['actualNewDegenerateFaceCount']for z in po),'actualSourceFacingReversalOccurrences':sum(z['actualLocalFacingReversedCount']for z in po)}
 a,b=out['A'],out['B'];gain=1-b['actual85UnknownRadialRawRMSMm']/a['actual85UnknownRadialRawRMSMm']
 cmp={'unknown_radial_raw_RMS_gain':gain>=th['minimumBUnknownRMSGain'],'no_more_physical_novel_or_reversal':all(b[k]<=a[k]for k in ('actualNewStrictPairOccurrences','actualNewDegenerateOccurrences','actualSourceFacingReversalOccurrences')),'held_local_shape_noninferior':b['actualWorstCaseHeldLocalRMSMm']<=a['actualWorstCaseHeldLocalRMSMm']*th['BHeldLocalWorldNoninferiorityRatio'],'seam_p95_noninferior':all(z['arms']['B']['actualSourceOrCandidateSeamTurnDeg']['P95']<=z['arms']['A']['actualSourceOrCandidateSeamTurnDeg']['P95']+th['BSeamP95NoninferiorityDeg']for z in cases),'local_depth_noninferior':b['actualWorstLocalDepthMAEMm']<=a['actualWorstLocalDepthMAEMm']*th['BLocalDepthNoninferiorityRatio']}
 dump(D/'result.json',{'scope':'Actual native calf/shin source-visible y/angular phase known; 85 original source vertex radial shapes not supplied, potentially visible, not occluded. Shared actual pinned leg field baseline vs bounded nonelliptic support; known source topology/rig/rim. Native diagnostic not captured animation; physical identity samples not CCD.','sourceQualificationSHA256':S(D/'qualification.json'),'sanitizedInputSHA256':S(D/'fit-input/profiles-chart.npz'),'profileFitReceiptSHA256':S(D/'fit-output/profile-fit-receipt.json'),'preregSHA256':S(D/'prereg.sha256'),'geometryFreezeSHA256':S(D/'geometry-freeze.sha256'),'candidateFreezeSHA256':S(D/'candidate-freeze.sha256'),'heldStockSHA256':S(rdir/'receipt.json'),'actualStockNativeSceneReadback':readback,'actualRawUnknownPointMetrics':raw,'actualSixHeldObservations':cases,'actualOriginalUniquePhysicalGeometryStates':len({x['arms']['source']['actualPhysicalWorldSHA256']for x in cases}),'actualUniquePhysicalStrictQueriesAllArms':len(memo),'arms':out,'comparativeB':cmp,'actualComparativeBUnknownRMSGain':gain,'actualEvaluationWallSeconds':time.perf_counter()-t})
 print(out,cmp,flush=True)
