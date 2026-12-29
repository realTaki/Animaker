from source import *
import time
lock('source-qualification.sha256');lock('source-dependencies.sha256');t=time.perf_counter();G=cfg();th=G['sourceQual'];p,z,X,P,F,n,L,j=source();ch=chart(P,F,j);V=ch['localToPhysical'];I=ch['localF'];loops=ch['loops'];rim=np.concatenate(loops);inter=np.setdiff1d(np.arange(len(V)),rim);geo=bool(len(V)==th['expectedPatchVertices'] and len(I)==th['expectedPatchTriangles'] and ch['sourceEuler']==0 and ch['sourceComponents']==1 and ch['sourceOriented']and [len(x)for x in loops]==th['expectedRimSizes'])
print('actual chart',len(V),len(I),[len(x)for x in loops],ch['sourceEuler'],flush=True)
yy=np.linspace(P[V[rim],1].min(),P[V[rim],1].max(),G['stationCount']);knee=j[G['knee']];ank=j[G['ankle']];cams=G['cameras'];R0=np.array([prior.camera_axes(c['yaw'],c['pitch'])[0][[0,2]]for c in cams]);target=np.array([knee[0],yy.mean(),(knee[2]+ank[2])/2]);srows=[];polys=[];supports=[];pars=[]
for y,(xy,m)in zip(yy,sections(P,F,yy)):
 if not m['closed']:srows.append({'yM':float(y),**m});continue
 v=xy@R0.T;s=np.stack([v.min(0),v.max(0)],axis=1);pp,bone=cardinal(s,y,knee,ank);ap=sample_ellipse(pp,bone,np.arange(2048)*2*np.pi/2048);allpr=ap@R0.T;pr=np.stack([allpr.min(0),allpr.max(0)],axis=1);ob=abs(pr[2:]-s[2:])*1000
 srows.append({'yM':float(y),**m,'trueVisibleDirectionalMinMaxM':s.tolist(),'existingCardinalAsymmetricEllipsePositive':bool(min(pp[1:])>0),'sourceOnlyCardinalFamilyObliqueMaxResidualMm':float(ob.max()),'sourceOnlyCardinalFamilyObliqueRMSMm':float(np.sqrt(np.mean(ob**2)))})
 polys.append(xy);supports.append(s);pars.append(pp)
print('real closed sections',sum(r.get('closed',False)for r in srows),'cardinal oblique errors',[(round(r['yM'],4),round(r.get('sourceOnlyCardinalFamilyObliqueMaxResidualMm',-1),3))for r in srows],flush=True)
# Original actual isolated left leg context. Visible chart vertices supplied only if first hit true native face.
iso=F[(P[F].mean(1)[:,0]>0)&(P[F].mean(1)[:,1]<knee[1]+.03)];seen=[];hits=[]
for c in cams:
 ax=prior.camera_axes(c['yaw'],c['pitch']);v,h,near,incident=prior.visible(P,iso,V[inter],ax,target,G['observationSpanM']);seen.append(v);hits.append((ax,h));print(c['id'],int(v.sum()),flush=True)
seen=np.asarray(seen);known=seen.any(0);seenfrac=float(known.mean());chartOK=bool(known.all() and len(inter)>0)
Rraw=p.array(z['pr']['attributes']['NORMAL']);affect=np.flatnonzero(np.isin(z['inv'],V));gap=float(np.linalg.norm(Rraw[affect]-Rraw[z['first'][z['inv'][affect]]],axis=1).max())
checks={'actual_native_two_rim_annulus':geo,'actual_nine_true_section_loops_and_positive_base_family':len(polys)==len(yy)==9 and all(x['existingCardinalAsymmetricEllipsePositive']for x in srows),'actual_nontrivial_measured_oblique_support':len(polys)==9 and sum(x.get('sourceOnlyCardinalFamilyObliqueMaxResidualMm',0)>=th['minObliqueCardinalResidualMm']for x in srows)>=th['requiredNontrivialStations'],'actual_all_interior_angle_chart_points_first_hit':seenfrac>=th['minVisibleInteriorFraction'],'actual_native_raw_rest_dupN_lineage':float(np.linalg.norm(X-P,axis=1).max()*1000)<=th['maxBindRestSourceDifferenceMm']and gap<=th['maxSourcePhysicalDuplicateNormalGap']}
private=D/'private-source';private.mkdir(exist_ok=False);np.savez_compressed(private/'source.npz',localToPhysical=V,localF=I,originalFaceIDs=ch['sourceFaceIDs'],rim=rim,interior=inter,physicalRawP=X,physicalWorldP=P,physicalF=F,actualObservedPerCamera=seen,sourceLocalRawP=X[V],sourceLocalWorldP=P[V],sectionY=yy,sectionSupports=np.asarray(supports).reshape(-1,4,2),cardinalPars=np.asarray(pars).reshape(-1,4),cameraTarget=target)
if len(polys)==9:
 np.savez_compressed(private/'actualSectionPolygons.npz',**{f'section{i}':v for i,v in enumerate(polys)})
q={'scope':'Actual source-isolated real original calf native cross section silhouette supports, source visible coordinate oracle. No source fit or held. Source topology and rim know source native, not reconstructed. Four source true actual cameras; radial interior P excluded from prospective fit.','sourceHashes':s61.PINS['PC'],'actualNativeChartV':len(V),'actualNativeChartT':len(I),'actualNativeRimCounts':[len(x)for x in loops],'actualNativeEuler':ch['sourceEuler'],'actualChartFaceSHA256':digest(I.astype('<i8')),'actualSourceCutYBounds':ch['cutYBounds'],'actualObservedStationY':yy.tolist(),'actualSourceSectionRows':srows,'actualSourceInteriorV':len(inter),'actualIsolatedVisibleInteriorUnion':int(known.sum()),'actualIsolatedVisiblePerCamera':dict(zip([c['id']for c in cams],seen.sum(1).astype(int).tolist())),'actualOriginalAffectedRawNormalDuplicateGap':gap,'actualSourceNativeRawRestWorldDifferenceMm':float(np.linalg.norm(X-P,axis=1).max()*1000),'actualPrivateSourceSHA256':S(private/'source.npz'),'checks':checks,'qualified':all(checks.values()),'actualSourceQualifierWallSeconds':time.perf_counter()-t}
if len(polys)==9:q['actualPrivateNativeSectionPolygonsSHA256']=S(private/'actualSectionPolygons.npz')
if q['qualified']:
 # Every actual original interior vertex has a real depth first hit. Only y and angular phase kept; discard radius and observed full XYZ.
 observed=np.empty((len(V),3),float);observed[rim]=P[V[rim]]
 firstView=[]
 for k,ii in enumerate(inter):
  cam=int(np.flatnonzero(seen[:,k])[0]);ax,h=hits[cam];xy=(P[V[ii]]-target)@ax[:2].T;observed[ii]=target+np.r_[xy,h[k]]@ax;firstView.append(cam)
 sourceObservationError=float(np.linalg.norm(observed-P[V],axis=1).max()*1000)
 y=observed[:,1];parm=np.asarray(pars,float);pi=np.stack([np.interp(y,yy,parm[:,i])for i in range(4)],axis=1);bone=ank+(y[:,None]-ank[1])/(knee[1]-ank[1])*(knee-ank)
 dx=(observed[:,0]-bone[:,0]-pi[:,0])/pi[:,1];dz0=observed[:,2]-bone[:,2];dz=dz0/np.where(dz0>0,pi[:,2],pi[:,3]);rad=np.sqrt(dx*dx+dz*dz);assert np.min(rad)>0.1 and np.max(rad)<3;angles=np.arctan2(dx,dz)
 O=D/'fit-input';O.mkdir(exist_ok=False);f=O/'profiles-chart.npz';np.savez_compressed(f,localF=I.astype('<i4'),localE=ch['localE'].astype('<i4'),localVertexCount=np.asarray(len(V),'<i4'),rimLocal=rim.astype('<i4'),rimBindP=X[V[rim]],localObservedY=y,localObservedAngle=angles,sourceKnownRestAffine=L[V],profileY=yy,observedSupportMinMax=np.asarray(supports),cameraRightXZ=R0,nativeKnee=knee,nativeAnkle=ank)
 q.update(actualObservationWorldRecoveryMaxMm=sourceObservationError,actualSanitizedFitInputSHA256=S(f),actualFirstHitCameraChoiceCounts=dict(zip([c['id']for c in cams],np.bincount(firstView,minlength=len(cams)).astype(int).tolist())),actualFitInputOnlySourceVisibleAngularAndY=True)
dump(D/'qualification.json',q)
print(checks,flush=True)
