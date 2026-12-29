"""Read-only actual frozen long/adaptive surface representation error and native stored normals; not new mesh."""
from profile import *
import time
T=time.monotonic()
G=json.load(open(D/'candidate-freeze.json'));C=PosedGLB(D/'candidate-neck-bridge.glb');assert sha(D/'candidate-neck-bridge.glb')==G['candidateSHA256'];Q=PosedGLB(L/'candidate-neck-bridge.glb')
native=np.unique(np.r_[bu,hu]);support=np.unique(np.r_[native,np.mod((native+np.r_[native[1:],native[0]+1])/2,1.)])
tt=np.linspace(.0125,.9875,79);expected=profile(support,tt);angles=np.tile(2*np.pi*support-np.pi,len(tt));target=expected.reshape(-1,3);rdir=np.stack([np.sin(angles),np.zeros(len(angles)),np.cos(angles)],1);orig=np.c_[np.full(len(target),O[0]),target[:,1],np.full(len(target),O[1])];expectedR=np.einsum('ij,ij->i',target-orig,rdir)
# Actual native indexed triangle ray intersections with exact diagnostic horizontal rays. The target is unchanged mathematical interpolation, not true source hidden depth.
def intersect(m):
 a=next(p for p in m.parts()if p.name=='neck.local-bridge.old-carrier/0');V=a.points[a.triangles];v0=V[:,0];e1=V[:,1]-v0;e2=V[:,2]-v0;out=[];uniq=[]
 for j in range(0,len(orig),64):
  D0=rdir[j:j+64,None,:];O0=orig[j:j+64,None,:];h=np.cross(D0,e2[None]);det=np.sum(e1[None]*h,axis=2);safe=np.where(abs(det)>1e-14,det,1.);s=O0-v0[None];u0=np.sum(s*h,axis=2)/safe;q=np.cross(s,e1[None]);v=np.sum(D0*q,axis=2)/safe;r=np.sum(e2[None]*q,axis=2)/safe;valid=(abs(det)>1e-14)&(u0>=-1e-7)&(v>=-1e-7)&(u0+v<=1+1e-7)&(r>0)
  for rr,ok in zip(r,valid):
   hit=np.sort(rr[ok]);groups=np.r_[True,np.diff(hit)>1e-6] if len(hit) else np.array([],bool);uniq.append(int(groups.sum()));out.append(float(hit.mean())if len(hit) else np.nan)
 out=np.array(out);unique=np.array(uniq);err=abs(out-expectedR)*1000;single=unique==1
 return {'actualDiagnosticRayCount':len(out),'exactSingleHitCount':int(single.sum()),'missCount':int((unique==0).sum()),'multipleDistinctHitCount':int((unique>1).sum()),'actualMatchedProfileAbsErrorMmMeanMedianP95Max':np.r_[err[single].mean(),np.percentile(err[single],[50,95,100])].tolist(),'actualCoveragePct':float(single.mean()*100),'matchedTrueNativeTriangleCount':len(V)}
old=intersect(Q);new=intersect(C)
# Actual intrinsic profile curvature and continuous tangent variation from exact native endpoint geometry.
t=np.linspace(0,1,321);P,V=profile(support,t,True);uV=unit(V);turn=np.degrees(np.arccos(np.clip((uV[1:]*uV[:-1]).sum(-1),-1,1))).sum(0);L0,U,r0,r1,d,dy,dr0,dr1=params(support);tau=t[:,None];dr=(6*tau**2-6*tau)*r0+(3*tau**2-4*tau+1)*dy*dr0+(-6*tau**2+6*tau)*r1+(3*tau**2-2*tau)*dy*dr1;d2=(12*tau-6)*r0+(6*tau-4)*dy*dr0+(-12*tau+6)*r1+(6*tau-2)*dy*dr1;k=abs(d2*dy)/np.maximum((dr**2+dy**2)**1.5,1e-12);maxIndex=np.unravel_index(k.argmax(),k.shape)
# Sample true rim area and profile center bounds along longitudinal station, quantifies actual waist shape.
bounds=[]
for x in np.linspace(0,1,9):
 a=profile(support,x)[0];XZ=a[:,[0,2]];area=abs(np.sum(XZ[:,0]*np.roll(XZ[:,1],-1)-XZ[:,1]*np.roll(XZ[:,0],-1)))/2
 bounds.append({'t':float(x),'actualContinuousProfileBBoxWidthDepthMm':((XZ.max(0)-XZ.min(0))*1000).tolist(),'actualContinuousProfileXZAreaMm2':float(area*1e6),'actualBBoxCenterXZMm':((XZ.max(0)+XZ.min(0))*500).tolist()})
# Native head endpoint stored normal before/after vs actual retained sidecar, new joint shared normal. Read direct standard GLB arrays.
ro={n:p for a,j,n,p in C.surfaces()};name='head/0';p0=ro[name];P0=C.array(p0['attributes']['POSITION']);N0=C.array(p0['attributes']['NORMAL']);I0=C.array(p0['indices']).reshape(-1,3);ids=np.asarray(G['changedHeadNormalRawIDs']);actualSideN=geoNormals(physicalH,physicalF)[ii[ids]]
ang=lambda x,y:np.degrees(np.arccos(np.clip(np.sum(unit(x)*unit(y),axis=1),-1,1)))
oldN=ha['NORMAL'][ids];newN=N0[ids];before=ang(oldN,actualSideN);after=ang(newN,actualSideN)
Nbridge=C.array(ro['neck.local-bridge.old-carrier/0']['attributes']['NORMAL']);nhi=sum(G['ringCounts'][:-1]);assert np.array_equal(Nbridge[nhi:],N0[hi]);unch=np.ones(len(N0),bool);unch[ids]=False;assert np.array_equal(N0[unch],ha['NORMAL'][unch])
rec={'oldNativeLongSHA256':sha(L/'candidate-neck-bridge.glb'),'adaptiveNativeSHA256':sha(D/'candidate-neck-bridge.glb'),'actualSameAnalyticProfileRepresentation':{'long':old,'adaptive':new},'actualUnchangedContinuousProfile':{'supportRays':len(support),'intrinsicTotalTangentTurnDegMinMedianP95Max':np.percentile(turn,[0,50,95,100]).tolist(),'intrinsicCurvaturePerMeterP50P95Max':np.percentile(k,[50,95,100]).tolist(),'maximumCurvatureRadiusMm':float(1000/k.max()),'maxCurvatureAtT':float(t[maxIndex[0]]),'maxCurvaturePolarDeg':float((support[maxIndex[1]]*2-1)*180),'profileNativeSupportSections':bounds},'actualShadingNormalRebind':{'changedRawRows':len(ids),'physicalRimVertices':len(np.unique(ii[ids])),'oldHeadStoredVsRetainedSideGeometryDegMinMedianP95Max':np.percentile(before,[0,50,95,100]).tolist(),'newHeadStoredVsRetainedSideGeometryDegMinMedianP95Max':np.percentile(after,[0,50,95,100]).tolist(),'newUpperNativeSeamStoredNormsExact':True,'allRemainingOldRawNormalsExact':True},'scope':'Read-only dense actual radial surface intersections compare two frozen real indexed neck meshes against the exact shared analytic profile, not ground-truth. Cumulative true analytic curvature is unchanged by discretization. Separate actual normal comparison; no shape fitting or new candidate.', 'elapsedSeconds':time.monotonic()-T};(D/'profile-diagnosis.json').write_text(json.dumps(rec,indent=2)+'\n');print(json.dumps(rec,indent=2))
