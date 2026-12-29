"""Actual current role pair original native key/rest qualification. No fitted C or held subframes."""
from native import *
import time
t0=time.monotonic();sj,sb,sh=glb(P['source']['path'],P['source']['glbSHA256']);tj,tb,th=glb(P['target']['path'],P['target']['glbSHA256']);assert len(sj['animations'])==29 and len(tj['animations'])==13
S=Scene(sj,sb);W=Scene(tj,tb);sbm=bind(sj,sb);tbm=bind(tj,tb);tt,sch=anim(sj,sb,P['source']['motion']);assert len(tt)==85 and len(sch)==53
A={};different=[]
for (i,p),vs in sch.items():
 name=sj['nodes'][i]['name'];k=W.nm[name];sp=sj['nodes'][S.pa[i]]['name'];tp=tj['nodes'][W.pa[k]]['name'];assert sp==tp and np.array_equal(sbm[name],tbm[name]) and np.array_equal(sbm[sp],tbm[tp])
 assert np.array_equal(np.linalg.inv(sbm[sp])@sbm[name],np.linalg.inv(tbm[tp])@tbm[name])
 if not np.array_equal(S.local[i],W.local[k]):different.append(name)
 A[k,p]=vs.copy()
root=W.nm['root'];assert np.array_equal(sbm['root'],tbm['root']);parent0=W.world()[W.pa[root]]
A[root,'translation']=np.asarray([W.local[root,:3,3]+np.linalg.solve(parent0[:3,:3],np.array([0.,0.,V*min(float(t),T)]))for t in tt],np.float32);assert len(A)==54
foot={s:W.foot(s)for s in 'lr'};targets={};lengths={};rows={}
for side,(i,f,other)in foot.items():
 k=P['fixedMaterialContact'][side]['anchorNativeKey'];assert float(tt[k])==P['fixedMaterialContact'][side]['actualAnchorTime']
 ma=W.world(A,k=k);v0=W.deform(ma,i);x=v0[W.mesh(i)['I'][f]].mean(0);x[1]=0;_,_,step=phase(side,tt[k]);targets[side]=(x,step)
 n=[W.nm[f'{part}_{side}']for part in ('thigh','calf','foot')];lengths[side]=norm(np.diff(np.asarray([tbm[tj['nodes'][u]['name']][:3,3]for u in n]),axis=0))
 assert np.max(abs(lengths[side]-[norm(W.local[u,:3,3])for u in n[1:]]))<1e-7
 rows[side]={'nativeOutsoleV':len(W.mesh(i)['bind']),'nativeOutsoleT':len(W.mesh(i)['I']),'exactRigidFoot':True,'anchorFace':f,'otherMaterialFaces':len(other),'nativeLengthsM':lengths[side].tolist(),'sourceRestFloorM':float(W.mesh(i)['bind'][:,1].min()),'targetAnchorMetres':x.tolist(),'keys':[]}
for k,t in enumerate(tt):
 ma=W.world(A,k=k)
 for side,(i,f,other) in foot.items():
  q,u,step=phase(side,t);w=weight(u);n=[W.nm[f'{part}_{side}']for part in ('thigh','calf','foot')];H,K,F=ma[n,:3,3];d0=unit(K-H);d1=unit(F-K);normal=norm(np.cross(d0,d1));a=W.deform(ma,i)[W.mesh(i)['I'][f]].mean(0);p,st=targets[side];worldTarget=p+np.array([0.,0.,(step-st)*V*T]);dd=w*(worldTarget-a);goal=F+dd;reach=norm(goal-H);L=lengths[side].sum()
  rows[side]['keys'].append({'key':k,'nativeTime':float(t),'phase':u,'influence':w,'actualBendDeg':angle(d0,d1),'actualKneePlaneSin':float(normal),'nativeAnchorHeightMm':float(a[1]*1000),'nativeFullContactTargetErrorMm':float(norm(a-worldTarget)*1000),'requestedWeightedAnkleCorrectionMm':float(norm(dd)*1000),'originalFullWeightedRequestBeyondMaxReachMm':float(max(0,reach-.9985*L)*1000)})
w0=W.world(A,k=0);w1=W.world(A,k=len(tt)-1);rt0=w0[root,:3,3];rt1=w1[root,:3,3]
seam={}
for side in 'lr':
 n=[W.nm[f'{part}_{side}']for part in ('thigh','calf','foot')]
 seam[side]={'actualRootRelativeEndpointJointMaxMm':float(norm((w1[n,:3,3]-rt1)-(w0[n,:3,3]-rt0)).max()*1000),'actualRootRelativeEndpointRotationMaxDeg':max(rotangle(w0[i,:3,:3],w1[i,:3,:3])for i in n)}
summary={}
for side,z in rows.items():
 a=[x for x in z['keys']if x['influence']>0];core=[x for x in a if x['influence']>=1-1e-9];summary[side]={'activeKeys':len(a),'coreKeys':len(core),'minimumActiveOriginalBendDeg':min(x['actualBendDeg']for x in a),'minimumActiveKneePlaneSin':min(x['actualKneePlaneSin']for x in a),'actualCoreAnchorMeanAbsHeightMm':float(np.mean([abs(x['nativeAnchorHeightMm'])for x in core])),'originalWeightedRequestsReachExceededCore':sum(x['originalFullWeightedRequestBeyondMaxReachMm']>1e-4 for x in core),'originalWeightedRequestsReachExceededAllActive':sum(x['originalFullWeightedRequestBeyondMaxReachMm']>1e-4 for x in a),'originalMaxRequestedDeltaMm':max(x['requestedWeightedAnkleCorrectionMm']for x in a),'originalMaxReachExcessMm':max(x['originalFullWeightedRequestBeyondMaxReachMm']for x in a)}
# A source-only original axes, one additional native action, actual protected data exact.
app=Append(tj,tb);app.action('Q4e7_new_A_RestAxis_Walk',tt,A);app.save(D/'A-native.glb');cj,cb,ch=glb(D/'A-native.glb')
assert cb[:len(tb)]==tb and tj['animations']==cj['animations'][:len(tj['animations'])] and all(tj[k]==cj[k]for k in tj if k not in ['buffers','bufferViews','accessors','animations'])
t,ar=anim(cj,cb,'Q4e7_new_A_RestAxis_Walk');assert np.array_equal(tt,t)and all(np.array_equal(v,ar[k])for k,v in A.items())
r={'scope':'Actual native new role-pair rest and exact 85 source key metadata/contact feasibility only; no held subframe inspected, no new fit. Explicitly not historical e7 source byte identity. Current actual original roles user-authorized.','priorRestoreSHA':sha(D/'source-restore-receipt.json'),'sourceSHA':sh,'targetSHA':th,'nativeA_SHA':ch,'nativeKeys':len(tt),'sourceCommonChannels':len(sch),'newAChannels':len(A),'actualCommonBindAxesParentsExact':True,'actualLocalDefaultDifferences':different,'exactOriginalTargetBytesAndMetadata':True,'actualRootDisplacementM':(rt1-rt0).tolist(),'expectedRootDisplacementM':V*T,'actualRootRelativeSeam':seam,'actualNativeKeySummary':summary,'actualTargets':rows,'actualElapsedSeconds':time.monotonic()-t0}
write(D/'qualification.json',r);print({k:v for k,v in r.items()if k!='actualTargets'});print('actual soles',[(s,{k:v for k,v in z.items()if k!='keys'})for s,z in rows.items()])
