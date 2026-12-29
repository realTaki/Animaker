"""Actual native held shape, paired source parameter grid, and strict physical contacts."""
from source import *
from source_readback import verify
from strict_crossing_gate import exact,cross_exact
import time
def parameter_sample(P,rr,cc):
    P=P[:2*len(rr)*len(cc)].reshape(2,len(rr),len(cc),3)
    y=np.arange(M+1);x=np.arange(N+1);iy=np.clip(np.searchsorted(rr,y,side='right')-1,0,len(rr)-2);ix=np.clip(np.searchsorted(cc,x,side='right')-1,0,len(cc)-2)
    v=(y-rr[iy])/(rr[iy+1]-rr[iy]);u=(x-cc[ix])/(cc[ix+1]-cc[ix]);v=v[:,None,None];u=u[None,:,None]
    a=P[:,iy[:,None],ix[None,:]];b=P[:,iy[:,None],ix[None,:]+1];c=P[:,iy[:,None]+1,ix[None,:]];d=P[:,iy[:,None]+1,ix[None,:]+1]
    tri0=a+u*(b-a)+v*(c-a);tri1=d+(1-u)*(c-d)+(1-v)*(b-d)
    return np.where((u+v<=1)[None],tri0,tri1)
def shape(src,can,sel):
    ref=src[:2*K].reshape(2,M+1,W,3);R=np.array(sel['actualOriginalRowsSelected']);C=np.array(sel['actualOriginalColsSelected']);approx=parameter_sample(can,R,C)
    e=np.linalg.norm(approx-ref,axis=-1)*1000
    rg=ref[0]-ref[1];cg=approx[0]-approx[1];refLength=np.linalg.norm(rg,axis=-1);cl=np.linalg.norm(cg,axis=-1);signed=(cg*rg).sum(-1)/np.maximum(refLength,1e-20)
    gapError=np.linalg.norm(cg-rg,axis=-1)*1000;mag=np.abs(cl-refLength)*1000
    out={'actualCorrespondedNativeGridSurfaceP95Mm':float(np.percentile(e,95)),'actualOuterSurfaceP95Mm':float(np.percentile(e[0],95)),'actualInnerSurfaceP95Mm':float(np.percentile(e[1],95)),'actualCorrespondedNativeGridSurfaceRMSMm':float(np.sqrt(np.mean(e*e))),'actualPairedGapVectorErrorP95Mm':float(np.percentile(gapError,95)),'actualPairedGapMagnitudeErrorP95Mm':float(np.percentile(mag,95)),'actualMinSourceGapMm':float(refLength.min()*1000),'actualMinCandidateSignedGapMm':float(signed.min()*1000),'actualSourceGapBelowHalfMm':int(np.count_nonzero(refLength<.0005)),'actualNewCandidateSignedGapBelowHalfMm':int(((signed<.0005)&(refLength>=.0005)).sum()),'actualCandidateSignedNonpositiveGap':int((signed<=0).sum()),'actualNativeSamplePoints':int(ref.shape[1]*ref.shape[2])}
    return out,e.ravel(),gapError.ravel(),mag.ravel()
def face_quality(P,F,n,m):
    k=(n+1)*(m+1);t=F[:2*n*m];x=P[t];v=np.cross(x[:,1]-x[:,0],x[:,2]-x[:,0]);ln=np.linalg.norm(v,axis=1);gap=(P[t]-P[t+k]).mean(1);dot=(v*gap).sum(1)/np.maximum(ln,1e-20)
    tt=P[F];area=np.linalg.norm(np.cross(tt[:,1]-tt[:,0],tt[:,2]-tt[:,0]),axis=1)/2
    return {'actualOuterFaceCount':len(t),'actualDegenerateAllNativeFaces':int((area<=1e-12).sum()),'actualNonpositiveOuterGapFacingFaces':int((dot<=0).sum()),'actualMinimumOuterSignedThicknessAtFaceMm':float(dot.min()*1000),'actualAllNativeMinFaceAreaMm2':float(area.min()*1e6)}
def self_cross(P,F,restP):
    # Weld source-identical position groups from rest; retain actual world vertex
    # representative for exact predicates, verify posed duplicates stay coincident.
    _,first,inv=np.unique(np.round(restP,7),axis=0,return_inverse=True,return_index=True)
    q=P[first];dev=np.linalg.norm(P-q[inv],axis=1);assert dev.max()<=1e-7
    f=inv[F];pairs=exact(q,f,np.ones(len(f),bool))
    return pairs, float(dev.max())
def context(parts,bootP,aP,bP):
    lo=np.min(np.vstack((bootP,aP,bP)),axis=0)-1e-10;hi=np.max(np.vstack((bootP,aP,bP)),axis=0)+1e-10;pp=[];ff=[];labels=[];v=0
    for part in parts:
        if part.name in ['Suede boot l/0','Suede boot r/0']:continue
        P,F=part.points,part.triangles
        if np.any(P.max(0)<lo)or np.any(P.min(0)>hi):continue
        pp.append(P);ff.append(F+v);v+=len(P);labels.extend((part.name,i)for i in range(len(F)))
    assert pp
    return np.concatenate(pp),np.concatenate(ff),labels
def consume_context(P,F,ctx):
    p,f,ids=ctx;pairs=cross_exact(P,F,p,f);s={ids[j]for i,j in pairs};return pairs,s
if __name__=='__main__':
    for line in (D/'prereg.sha256').read_text().splitlines():
        h,p=line.split(maxsplit=1);assert S(D/p.strip())==h
    cr=json.load(open(D/'candidate-receipt.json'));cfg=json.load(open(D/'config.json'));assert cr['actualPreregSHA256']==S(D/'prereg.sha256')
    g,p=load();actual={'Source':p,'A':PosedGLB(D/'candidates/A.glb'),'B':PosedGLB(D/'candidates/B.glb')}
    checks={a:verify(g,p,D/'candidates'/f'{a}.glb',cr['arms'][a]['actualNativeBoots'])for a in ['A','B']}
    rest={a:{s:actual[a].parts(only=['Suede boot '+s])[0]for s in SIDES}for a in actual}
    rows=[];aggregates={a:{s:{'surface':[],'gap':[],'mag':[]}for s in SIDES}for a in ['A','B']}
    O=D/'private-geometry';O.mkdir(exist_ok=False)
    for case in cfg['cases']:
        t0=time.monotonic();pose={'clip':case['clip'],'time':case['time']} if case['clip']else {}
        pp={a:actual[a].parts(**pose)for a in actual};maps={a:{z.name:z for z in pp[a]}for a in pp}
        # Every unchanged native role part, at this actual true held state.
        outside=[k for k in maps['Source']if k not in ['Suede boot l/0','Suede boot r/0']]
        assert all(set(maps['Source'])==set(maps[a]) for a in ['A','B'])
        ox={a:max(float(np.max(np.abs(maps['Source'][n].points-maps[a][n].points)))for n in outside)for a in ['A','B']}
        assert all(np.array_equal(maps['Source'][n].triangles,maps[a][n].triangles)for n in outside for a in ['A','B'])
        row={'actualCase':case,'actualAllOutsideVertexMaxAbsErrorM':ox,'sides':{},'actualCrossBootPairs':{}}
        for side in SIDES:
            key='Suede boot '+side+'/0';z={a:maps[a][key]for a in actual};P0,F0=z['Source'].points,z['Source'].triangles
            ctx=context(pp['Source'],P0,z['A'].points,z['B'].points)
            p0,origSet=consume_context(P0,F0,ctx)
            self0,dup0=self_cross(P0,F0,rest['Source'][side].points)
            rr={'actualReferenceNativeBootSelfStrictPairs':len(self0),'actualReferenceNativeContextStrictPairOccurrences':len(p0),'actualReferenceUniqueOriginalContextFaceIDs':len(origSet),'actualOriginalSourceFaceQuality':face_quality(P0,F0,N,M),'arms':{}}
            np.savez_compressed(O/f'{case["id"]}-{side}-Source-contact.npz',selfPairs=self0,contextPairs=p0,contextIDs=np.asarray(ctx[2],dtype=str))
            for a in ['A','B']:
                P,F=z[a].points,z[a].triangles;sel=cr['arms'][a]['actualNativeBoots'][side];ids=sel['actualRetainedNativeRawIDs']
                actualExactRetained=float(np.max(np.abs(P-P0[ids])))
                m,e,ga,mag=shape(P0,P,sel)
                # rest is a design/training source, evaluated separately, excluded held aggregation.
                if case['clip']:
                    for k,val in [('surface',e),('gap',ga),('mag',mag)]:aggregates[a][side][k].append(val)
                ss,dup=self_cross(P,F,rest[a][side].points);pairs,s=consume_context(P,F,ctx);news=sorted(s-origSet);lost=sorted(origSet-s)
                np.savez_compressed(O/f'{case["id"]}-{side}-{a}-contact.npz',selfPairs=ss,contextPairs=pairs,newContextOriginalFaceIDs=np.asarray(news,dtype=str).reshape(-1,2),lostOriginalFaceIDs=np.asarray(lost,dtype=str).reshape(-1,2))
                m.update({'actualRetainedNativePosedMaxAbsM':actualExactRetained,'actualNativePhysicalSeamCopyMaxM':dup,'actualSourceRelativeStrictSelfCount':len(ss),'actualOriginalContextStrictPairOccurrences':len(pairs),'actualUniqueOriginalContextFaceIDs':len(s),'actualNewOriginalContextFaceIDs':len(news),'actualLostOriginalContextFaceIDs':len(lost),'actualNewContextOriginalFacePartCounts':{k:sum(x[0]==k for x in news)for k in sorted({x[0]for x in news})},'actualFaceQuality':face_quality(P,F,NEWN,NEWM)})
                rr['arms'][a]=m
            row['sides'][side]=rr
        for a in ['Source','A','B']:
            x=maps[a]['Suede boot l/0'];y=maps[a]['Suede boot r/0'];row['actualCrossBootPairs'][a]=len(cross_exact(x.points,x.triangles,y.points,y.triangles))
        row['actualGeometryEvaluationSeconds']=time.monotonic()-t0;rows.append(row)
        print(case['id'],'crossBoots',row['actualCrossBootPairs'],'sides',[(s,rr['actualReferenceNativeBootSelfStrictPairs'],[(a,z['actualCorrespondedNativeGridSurfaceP95Mm'],z['actualPairedGapVectorErrorP95Mm'],z['actualSourceRelativeStrictSelfCount'],z['actualNewOriginalContextFaceIDs'])for a,z in rr['arms'].items()])for s,rr in row['sides'].items()],flush=True)
    agg={}
    for a in aggregates:
        agg[a]={}
        for s in SIDES:
            agg[a][s]={k:float(np.percentile(np.concatenate(v),95))for k,v in aggregates[a][s].items()}
        agg[a]['pooled']={k:float(np.percentile(np.concatenate([x for s in SIDES for x in aggregates[a][s][k]]),95))for k in ['surface','gap','mag']}
    receipt={'scope':'Known actual native source paired original parameter-grid corresponding sample physical shape/gap; no hidden fitting. All source fixed context faces stable native part name+original triangle index and exact outside vertex arrays at each actual pose. Target LOD faces differ: context comparison is original unchanged context face-ID occurrence, not exact target/source crossing-pair identity. Cross-boot contacts count only, absolute zero B; self strict count, zero B. Rest training sanity excluded pooled independent actual native clip aggregates.','actualSourceSHA256':S(SRC),'actualCandidateReceiptSHA256':S(D/'candidate-receipt.json'),'actualExactSourceReadback':checks,'actualCases':rows,'actualHeldPooledP95MM':agg}
    # Raw witness arrays remain private; include compact hashes.
    receipt['actualPrivateWitnessFileSHA256']={f.name:S(f)for f in O.glob('*.npz')}
    (D/'geometry-result.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n');print('AGGREGATE',agg,flush=True)
