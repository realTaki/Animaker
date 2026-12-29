"""Actual native skin-gap, full original fixed-context contact and source-relative exact original triangle IDs."""
from owner_source import *
from source_readback import verify
from strict_crossing_gate import exact,cross_exact
import time
def J(p):return json.load(open(D/p))
def stats(v):
 x=np.asarray(v,float);return {'count':x.size,'min':float(x.min()),'P05':float(np.percentile(x,5)),'mean':float(x.mean()),'P50':float(np.percentile(x,50)),'P95':float(np.percentile(x,95)),'max':float(x.max())}
def rawpair(x):
 return {tuple(map(int,z))for z in x}
def src_context(pa,pb,parts):
    # Union A/B exact broad posed AABB: no potentially intersecting fixed
    # original native face excluded. All original external posed P/F exact.
    lo=np.minimum(pa.min(0),pb.min(0));hi=np.maximum(pa.max(0),pb.max(0));P=[];F=[];labels=[];offset=0
    for z in parts:
      if z.name in NAMES:continue
      if np.any(z.points.max(0)<lo)or np.any(z.points.min(0)>hi):continue
      t=z.points[z.triangles];keep=((t.max(1)>=lo)&(t.min(1)<=hi)).all(1);ff=z.triangles[keep]
      if not len(ff):continue
      P.append(z.points);F.append(ff+offset);offset+=len(z.points);labels.extend((z.name,int(i))for i in np.flatnonzero(keep))
    assert P
    return np.concatenate(P),np.concatenate(F),labels
def ctx_set(P,F,context):
 x,y,lab=context;v=cross_exact(P,F,x,y)
 return v,{(int(a),lab[b][0],lab[b][1])for a,b in v}
def self_set(P,F,z):
    _,first,inv=exact_weld(z['raw']['POSITION'],F);dup=float(np.linalg.norm(P-P[first][inv],axis=1).max());assert dup<=1e-8
    ff=inv[F];v=exact(P[first],ff,np.ones(len(ff),bool))
    return v,rawpair(v),dup
def paired_metrics(P,F,z):
    raw=z['raw']['POSITION'].astype(float);v=P[:K]-P[K:2*K];native=raw[:K]-raw[K:2*K];g=np.linalg.norm(v,axis=1)*1000;ng=np.linalg.norm(native,axis=1)*1000
    e=np.abs(g-ng);m=cell_measures(P,F);neg=set(np.flatnonzero(m['signed'].ravel()<=0).tolist())
    t=P[F];normal=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);l=np.linalg.norm(normal,axis=1);degen=set(np.flatnonzero(l<=1e-12).tolist());unit=normal/np.maximum(l[:,None],1e-30)
    s={'actualPairedNativeGapMagnitudeMm':stats(g),'actualNominalRawSourceGapMm':stats(ng),'actualAbsoluteNominalGapErrorMm':stats(e),'actualGapBelowPoint9MmCount':int((g<.9).sum()),'actualPairedWallSignedProjectedGapMm':stats(m['signed'].ravel()*1000),'actualNegativeGapFacingTriangleIDs':len(neg),'actualMinTriangleAreaMm2':float(l.min()*500000),'actualDegenerateTriangleIDs':len(degen),'actualHingeP95Deg':float(np.percentile(m['turn'],95)),'actualNativePairedWallTriangleQualityP05':float(np.percentile(m['q'],5))}
    return s,g,e,neg,degen,unit,v
def predict_outer_shared_gap(p,c,z):
    # Native linear blend in the exact original outer skin domain. B must be
    # equal to this actual transformed raw gap; blended matrices need not be
    # rigid so this does NOT imply identical nominal material thickness.
    m=p._at_time(c['clip'],c['time'])if c['clip']else {}
    place=p.world(moved=m);skin=z['skin'];joint=np.array([place[j]for j in skin['joints']])
    if 'inverseBindMatrices'in skin:joint=joint@p.array(skin['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1)
    j=z['raw']['JOINTS_0'][:K].astype(int);w=z['raw']['WEIGHTS_0'][:K].astype(float);w=w/w.sum(1,keepdims=True)
    blend=np.einsum('vi,viab->vab',w,joint[j]);delta=z['raw']['POSITION'][:K].astype(float)-z['raw']['POSITION'][K:2*K].astype(float)
    return np.einsum('vab,vb->va',blend[:,:3,:3],delta)
def compare_pairs(ar,aset,br,bset):
 new=bset-aset;lost=aset-bset
 return {'actualOriginalRawTrianglePairCount':len(ar),'actualBRawTrianglePairCount':len(br),'actualNovelExactOriginalFacePairOccurrences':len(new),'actualLostExactOriginalFacePairOccurrences':len(lost),'actualFirstNewExactOriginalFacePairs':sorted(new)[:12]}
if __name__=='__main__':
 for l in (D/'prereg.sha256').read_text().splitlines():
    h,p=l.split(maxsplit=1);assert S(D/p)==h
 cfg=J('config.json');rec=J('candidate-receipt.json');assert rec['actualPreregSHA256']==S(D/'prereg.sha256')
 g,p=get_source();b=GLB(D/'candidate.glb');v=PosedGLB(b.path);z={n:part(g,p,n)for n in NAMES};check,protected=verify(g,p,b,rec,cfg)
 O=D/'private-geometry';O.mkdir(exist_ok=False);collect={a:{n:{'gap':[],'gapErr':[]}for n in NAMES}for a in ('A','B')};rows=[]
 for case in cfg['heldStates']:
    start=time.monotonic();A=p.parts(clip=case['clip'],time=case['time']);B=v.parts(clip=case['clip'],time=case['time']);a={x.name:x for x in A};b={x.name:x for x in B};assert list(a)==list(b)
    for n,x in a.items():
        y=b[n];assert np.array_equal(x.triangles,y.triangles)
        if n in NAMES:assert np.array_equal(x.points[protected[n]],y.points[protected[n]])
        else:assert np.array_equal(x.points,y.points)
    row={'case':case,'actualOriginalAllIndexArraysExact':True,'actualFullOutsideWorldAndOuterRimVertexArraysExact':True,'shells':{},'betweenShells':{}}
    for n in NAMES:
        x,y=a[n],b[n];F=x.triangles;P=x.points;Q=y.points;info=z[n];sa,ga,ea,na,da,ua,va=paired_metrics(P,F,info);sb,gb,eb,nb,db,ub,vb=paired_metrics(Q,F,info)
        if case['clip']:
            for arm,gap,err in [('A',ga,ea),('B',gb,eb)]:collect[arm][n]['gap'].append(gap);collect[arm][n]['gapErr'].append(err)
        predicted=predict_outer_shared_gap(p,case,info);res=float(np.linalg.norm(predicted-vb,axis=1).max());assert res<=1e-9
        adep=np.linalg.norm(Q-P,axis=1)*1000;angle=np.degrees(np.arccos(np.clip(np.sum(ua*ub,axis=1),-1,1)))
        sa0,ss0,dup0=self_set(P,F,info);sa1,ss1,dup1=self_set(Q,F,info);ctx=src_context(P,Q,A);ca0,cs0=ctx_set(P,F,ctx);ca1,cs1=ctx_set(Q,F,ctx)
        np.savez_compressed(O/f'{case["id"]}-{n[:-2]}.npz',sourceNegativeFaceIDs=np.array(sorted(na),int),candidateNegativeFaceIDs=np.array(sorted(nb),int),sourceDegenerateFaceIDs=np.array(sorted(da),int),candidateDegenerateFaceIDs=np.array(sorted(db),int),sourceSelfPairs=sa0,candidateSelfPairs=sa1,sourceContextPairs=ca0,candidateContextPairs=ca1,contextExactOriginalFaceIDs=np.asarray(ctx[2],str),actualSourcePairedGapMm=ga,actualBPairedGapMm=gb)
        s={'A':sa,'B':sb,'actualNewNegativeFacingExactNativeFaceIDs':len(nb-na),'actualLostNegativeFacingExactNativeFaceIDs':len(na-nb),'actualFirstNewNegativeFacingExactNativeFaceIDs':sorted(nb-na)[:12],'actualNewDegenerateExactFaceIDs':len(db-da),'actualSourceDuplicateSeamMaxM':dup0,'actualCandidateDuplicateSeamMaxM':dup1,'actualFixedContextOriginalFaces':len(ctx[2]),'actualProtectedExteriorWorldVerticesExact':True,'actualAllOuterGeometricFacesUnitNormalsExact':bool(np.array_equal(ua[:T],ub[:T])),'actualCandidateInnerAndInnerRimDisplacementMm':stats(adep[np.setdiff1d(np.arange(len(P)),protected[n])]),'actualGeometricFaceNormalChangeDeg':stats(angle),'actualPredictedSharedNativeSkinGapVectorVsBMaxResidualM':res,'self':compare_pairs(sa0,ss0,sa1,ss1),'fixedContext':compare_pairs(ca0,cs0,ca1,cs1)}
        row['shells'][n]=s
    pairs={}
    for arm,z0 in [('A',a),('B',b)]:
        x,y=[z0[n]for n in NAMES];pr=cross_exact(x.points,x.triangles,y.points,y.triangles);pairs[arm]=(pr,rawpair(pr));np.save(O/f'{case["id"]}-between-{arm}.npy',pr)
    row['betweenShells']=compare_pairs(*pairs['A'],*pairs['B']);row['actualGeometrySeconds']=time.monotonic()-start;rows.append(row)
    print(case['id'],[(n,r['A']['actualAbsoluteNominalGapErrorMm']['P95'],r['B']['actualAbsoluteNominalGapErrorMm']['P95'],r['B']['actualPairedNativeGapMagnitudeMm']['min'],r['actualNewNegativeFacingExactNativeFaceIDs'],r['self']['actualNovelExactOriginalFacePairOccurrences'],r['fixedContext']['actualNovelExactOriginalFacePairOccurrences'])for n,r in row['shells'].items()],row['actualGeometrySeconds'],flush=True)
 agg={}
 for arm,v0 in collect.items():
    agg[arm]={n:{'heldGapMm':stats(np.concatenate(v0[n]['gap'])),'heldAbsoluteNominalGapErrorMm':stats(np.concatenate(v0[n]['gapErr']))}for n in NAMES}
 allstates={}
 for n in NAMES:
    s=[x['shells'][n]for x in rows]
    allstates[n]={'actualSourceNegativeFacingOccurrences':sum(x['A']['actualNegativeGapFacingTriangleIDs']for x in s),'actualBNegativeFacingOccurrences':sum(x['B']['actualNegativeGapFacingTriangleIDs']for x in s),'actualNovelNegativeFacingExactFaceOccurrences':sum(x['actualNewNegativeFacingExactNativeFaceIDs']for x in s),'actualSourceDegenerateOccurrences':sum(x['A']['actualDegenerateTriangleIDs']for x in s),'actualBDegenerateOccurrences':sum(x['B']['actualDegenerateTriangleIDs']for x in s),'actualNovelDegenerateExactFaceOccurrences':sum(x['actualNewDegenerateExactFaceIDs']for x in s),'actualAllStatesBMinGapMm':min(x['B']['actualPairedNativeGapMagnitudeMm']['min']for x in s),'actualMaxInnerDisplacementMm':max(x['actualCandidateInnerAndInnerRimDisplacementMm']['max']for x in s),'actualSharedOuterTransformGapResidualM':max(x['actualPredictedSharedNativeSkinGapVectorVsBMaxResidualM']for x in s)}
    for field in ('self','fixedContext'):
        allstates[n][field]={k:sum(x[field][k]for x in s)for k in ('actualOriginalRawTrianglePairCount','actualBRawTrianglePairCount','actualNovelExactOriginalFacePairOccurrences','actualLostExactOriginalFacePairOccurrences')}
 out={'scope':'Actual native fixed geometry I/P/N/skin rig; only legal explicit corresponding inner/rim J/W copied. Exact exterior and all other world vertices. True original same-source I face-pair IDs, source and B shared fixed context owner/face roster. Actual gap magnitude vs original nominal raw material thickness (not physical measured moving cloth); B actual common blended outer transform can alter gap. Source existing defects separate. Seven held native state cases plus rest regression; contact/facing/degeneracy gates include all eight, held thickness aggregate excludes rest. Proper crossing only, not swept/coplanar/tangent.','actualCandidateReceiptSHA256':S(D/'candidate-receipt.json'),'actualRawNativeReadback':check,'heldAggregate':agg,'allStateShellContactSummary':allstates,'actualAllStatesBetweenShells':{k:sum(x['betweenShells'][k]for x in rows)for k in ('actualOriginalRawTrianglePairCount','actualBRawTrianglePairCount','actualNovelExactOriginalFacePairOccurrences','actualLostExactOriginalFacePairOccurrences')},'actualRows':rows,'actualPrivateWitnessSHA256':{f.name:S(f)for f in sorted(O.iterdir())}}
 (D/'geometry-result.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
