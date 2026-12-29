"""Certified native source pairing and rim-duplicate ownership, actual Willow only."""
from source import *
def paired_rows(z,limit):
    P=z['raw']['POSITION'];J=z['raw']['JOINTS_0'];Wgt=z['raw']['WEIGHTS_0']
    Q0=P[:K];Q1=P[K:2*K];dist=np.linalg.norm(Q0.astype(float)-Q1.astype(float),axis=1)
    assert np.all(dist>0)and np.all(dist<=limit)
    assert np.all(J>=0)and np.all(J<z['globalW'].shape[1])and np.all(Wgt>=0)and np.all(Wgt<=1)and np.max(np.abs(Wgt.astype(float).sum(1)-1))<=1e-6
    top,first,inv=exact_weld(P,z['F']);rep=first[inv];assert len(first)==2*K and np.array_equal(rep[:2*K],np.arange(2*K))
    assert np.array_equal(P,P[rep])and np.array_equal(z['globalW'],z['globalW'][rep])
    assert np.array_equal(z['P'],z['P'][rep])
    legal=np.flatnonzero((rep>=K)&(rep<2*K));outer=np.flatnonzero(rep<K);owners=rep[legal]-K
    assert len(legal)+len(outer)==len(P)and len(legal)==K+len(P[2*K:])//2
    p2=np.linalg.norm(P[legal].astype(float)-P[owners].astype(float),axis=1)
    assert np.array_equal(p2,dist[owners])and np.all(p2<=limit)
    actualRawJMatches=np.all(J==J[rep],axis=1);actualRawWMatches=np.all(Wgt.view('u1').reshape(len(P),-1)==Wgt[rep].view('u1').reshape(len(P),-1),axis=1)
    domain=f'{SH}:native-mesh-{z["mesh"]}:skin-{z["actualSkinIndex"]}-{digest(np.asarray(z["skin"]["joints"],dtype="<i8"))}:{z["inverseBindRawSHA256"]}'
    roster={'domain':domain,'positions':P.ravel().tolist(),'joints':J.ravel().tolist(),'weights':Wgt.ravel().tolist(),'owners':[{'group':'outerWall','id':i,'point':P[i].tolist(),'joints':J[i].tolist(),'weights':Wgt[i].tolist()}for i in range(K)],'pairs':[{'targetRow':int(i),'group':'outerWall','ownerId':int(o)}for i,o in zip(legal,owners)],'exteriorRawIDs':outer.tolist()}
    d={'actualNativeInnerPhysicalRows':K,'actualNativeInnerDuplicateRimRows':int(np.sum(legal>=2*K)),'actualNativeExteriorPhysicalRows':K,'actualNativeExteriorDuplicateRimRows':int(np.sum(outer>=2*K)),'actualTotalLegalRawTargetRows':len(legal),'actualOriginalRawRestPairDistanceMmMinP50P95Max':(np.percentile(dist,[0,50,95,100])*1000).tolist(),'actualAllLegalPairRawDistanceMaxMm':float(p2.max()*1000),'actualOriginalExactPhysicalDuplicateEffectiveGlobalW':True,'actualOriginalRawDuplicateExactJRows':int(actualRawJMatches[2*K:].sum()),'actualOriginalRawDuplicateExactWRows':int(actualRawWMatches[2*K:].sum()),'actualOriginalDuplicateRawRows':len(P)-2*K,'actualLegalTargetRowIDsSHA256':digest(legal.astype('<i8')),'actualCorrespondingOuterOwnerIDsSHA256':digest(owners.astype('<i8')),'actualProtectedExteriorAndOuterRimRawIDsSHA256':digest(outer.astype('<i8')),'actualSourceJointSlotDType':str(J.dtype),'actualSourceWeightSlotDType':str(Wgt.dtype),'actualPositiveSlotWeightSumMaxAbsError':float(np.max(np.abs(Wgt.astype(float).sum(1)-1))),'actualSameNativeSkinAndInverseBindDomain':domain,'actualNativeRawOuterInnerDifferentWeightRowCount':int(np.any(Wgt[:K]!=Wgt[K:2*K],axis=1).sum()),'actualNativeRawOuterInnerDifferentJointRowCount':int(np.any(J[:K]!=J[K:2*K],axis=1).sum())}
    return roster,d
