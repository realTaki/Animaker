"""Only after actual candidate freeze: original author global target P/shape, held RGB/depth
and native actual standard GLB weight overrides. Oracle floor never returned to fitter.
"""
from body_model import *
from section_measurements import *
from scipy.optimize import lsq_linear
from PIL import Image,ImageDraw,ImageFont
from base.qa.posed_glb import PosedGLB
from base.qa.strict_crossing_gate import exact
import cv2,time
T0=time.perf_counter()
S=Path('${ANIMAKE_SIROINO_SOURCE_AUDIT_ROOT}/PC-source-private.npz');GLB=Path('${ANIMAKE_SIROINO_SOURCE_AUDIT_ROOT}/PC-original-copy.glb')
assert sha(S)=='0f3c04fd75dedd1685e6710afc5fcc9523c42528750325708332d44f1af488f3' and sha(GLB)=='00bef6f5b2e095a557ebab89c50f56a558ca7c3236210f55f67135c081292029'
frozen=json.loads((D/'results/candidate-freeze.json').read_text());assert frozen['protocolSHA']==sha(D/'protocol.md')and frozen['observationLockSHA']==sha(D/'observations/observation-lock.json')
ob=json.loads((D/'observations/observation-lock.json').read_text());assert ob['evaluatorPrivateAuthorLockSHA']==sha(D/'truth-private/author-targets.json')
truth=json.loads((D/'truth-private/author-targets.json').read_text())
prior=np.load(D/'prior-private/local-only.npz');a=np.load(S);P,F,G=prior['P'],prior['F'],prior['groupD'];assert np.array_equal(P,a['P'])and np.array_equal(F,a['F'])
src=PosedGLB(GLB);prim=src.doc['meshes'][0]['primitives'][0];at=prim['attributes'];sourceid=src.array(at['_SOURCE_VERTEX_ID']).ravel().astype(int);I=src.array(prim['indices']).ravel().reshape(-1,3).astype(int);assert np.array_equal(sourceid[I],F)
assert np.array_equal(src.array(at['POSITION']),P[sourceid].astype('f4'))
assert np.array_equal(src.array(at['NORMAL'])[I],a['N'].astype('f4'))
for i in range(4):assert np.array_equal(src.array(at[f'TEXCOORD_{i}'])[I],a['UV'][:,:,i].astype('f4'))
assert src.doc['meshes'][0]['extras']['targetNames']==a['morph_names'].tolist()
for j,t in enumerate(prim['targets']):
    assert np.array_equal(src.array(t['POSITION']),a['morphP'][j,sourceid].astype('f4'))and np.array_equal(src.array(t['NORMAL']),a['morphN'][j,sourceid].astype('f4'))
assert np.array_equal(src.array(src.doc['skins'][0]['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1),np.linalg.inv(a['bind']).astype('f4'))
assert src.doc['skins'][0]['joints']==list(range(60))
# Same previous source original-copy output; explicitly reproduce common source NaN skin repairs.
W=a['W'].copy();valid=np.isfinite(W).all(1);rep=[]
for v in np.where(~valid)[0]:
    assert np.isnan(W[v]).all();u=np.unique(F[(F==v).any(1)]);j=u[valid[u]];k=int(j[np.argmin(np.linalg.norm(P[j]-P[v],axis=1))]);W[v]=W[k];rep.append([int(v),k])
J=src.array(at['JOINTS_0']).astype(int);w=src.array(at['WEIGHTS_0']);Wr=np.zeros((len(sourceid),60))
for j in range(4):np.add.at(Wr,(np.arange(len(sourceid)),J[:,j]),w[:,j])
Werr=float(abs(Wr-W[sourceid]/W[sourceid].sum(1,keepdims=True)).max())
# Exact native exporter Float32 slot-order and normalization, not a double-precision approximation.
JE=np.zeros((len(sourceid),4),'<u2');WE=np.zeros((len(sourceid),4),'<f4')
for i,v in enumerate(sourceid):
    z=np.where(W[v]>0)[0];z=z[np.argsort(-W[v,z],kind='stable')]
    JE[i,:len(z)]=z;WE[i,:len(z)]=W[v,z];WE[i]/=WE[i].sum()
assert np.array_equal(J,JE) and np.array_equal(w,WE.astype(float))
ids,first,rev=np.unique(sourceid,return_index=True,return_inverse=True);FF=rev[I];assert np.array_equal(ids[FF],F)
def native(morphs,clip=None,time=0.):
    q=src.parts(morphs=morphs,clip=clip,time=time)[0].points
    assert np.isfinite(q).all()and np.max(abs(q-q[first][rev]))<1e-10
    return q[first]
def norm_metric(Q,T):
    e=np.linalg.norm(Q-T,axis=1)*1000
    return {'N':len(e),'rmsMM':float(np.sqrt(np.mean(e**2))),'meanMM':float(e.mean()),'p95MM':float(np.percentile(e,95)),'maxMM':float(e.max())}
def deg_ids(q,f):
    t=q[f];return set(np.flatnonzero(np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)<1e-12).tolist())
def score(ma,mb,da,db):
    com=ma&mb
    if not com.any():raise ValueError('no actual common pixels')
    er=lambda x:x&~cv2.erode(x.astype('u1'),np.ones((3,3),np.uint8)).astype(bool)
    a,b=er(ma),er(mb);dist=lambda x:cv2.distanceTransform((~x).astype('u1'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    return {'IoU':float(com.sum()/(ma|mb).sum()),'symmetricContourPx':float((dist(b)[a].mean()+dist(a)[b].mean())/2),'actualCommonDepthMAEMM':float(abs(da[com]-db[com]).mean()*1000),'sourcePixels':int(ma.sum()),'candidatePixels':int(mb.sum()),'commonPixels':int(com.sum())}
def held_view(p,y):
    rgb,depth,wire=render(p,F,y,True);m=rgb_mask(rgb);return rgb,m,depth,wire
def floor(p,t):
    # Actual known true P read ONLY after freeze. Diagnostic, never a proposed output.
    target=(t-p).ravel()
    rows=[]
    for k,d in zip(CLASSES,G):
        A=d.reshape(8,-1).T;ls=lsq_linear(A,target,bounds=(0,1),method='bvls',tol=1e-12,max_iter=100);assert ls.success
        q=group_positions(P,d,ls.x);rows.append({'class':k,'oracleW':ls.x.tolist(),'trueRMS':norm_metric(q,t),'activeGroupCount':int((np.linalg.norm(A,axis=0)>0).sum())})
    return {'branches':rows,'best':min(rows,key=lambda r:r['trueRMS']['rmsMM']),'scope':'Oracle after freeze, true target P only to explain representation loss, not a fit candidate.'}
def pairs(q):
    x=exact(q,FF,np.ones(len(FF),bool));return set(map(tuple,x.tolist()))
def font(sz):return ImageFont.load_default(size=sz)
def drawboard(rows,name,headers,title,cell=214):
    WID=cell*len(headers)+20;HEIGHT=76+(cell+26)*len(rows)
    out=Image.new('RGB',(WID,HEIGHT),(244,247,250));d=ImageDraw.Draw(out);d.text((10,10),title,fill=(23,32,45),font=font(19))
    for i,h in enumerate(headers):d.text((10+i*cell,42),h,fill=(36,45,55),font=font(14))
    for j,(tag,vs) in enumerate(rows):
        y=66+j*(cell+26)
        d.text((10,y),tag,fill=(28,40,55),font=font(13))
        for i,q in enumerate(vs):
            im=Image.fromarray(q);im.thumbnail((cell,cell));out.paste(im,(10+i*cell,y+20))
    out.save(D/'results'/name,quality=91)
board=[];poseboard=[];allrows=[];contact_records=[]
E=D/'results/held';E.mkdir(exist_ok=True)
states=[('rest',None,0.),('Combined_L_half','Combined_L',.5),('Combined_L_full','Combined_L',1.)]
for c in frozen['actualCases']:
    case=c['case'];t=truth[case];targetKey=t['actualAuthorGlobalKey'];tf=D/f'truth-private/{case}-P.npy';assert sha(tf)==t['targetPSHA']
    PT=np.load(tf);assert np.array_equal(PT,P+a['morphP'][a['morph_names'].tolist().index(targetKey)])
    moved=np.linalg.norm(PT-P,axis=1)>1e-7
    models={'target':PT,'seed':P};nativeWeights={'target':{targetKey:1.},'seed':{}}
    for r in c['arms']:
        fn=D/f'results/candidates-private/{case}-{r["arm"]}-P.npy';assert sha(fn)==r['candidateSHA']
        q=np.load(fn);assert np.array_equal(q,group_positions(P,G[CLASSES.index(r['class'])],r['w']))
        assert r['nativeLocalShapeWeights']==weights_for_class(r['class'],r['w'])
        assert not any(k.startswith('All_')for k in r['nativeLocalShapeWeights'])
        models[r['arm']]=q;nativeWeights[r['arm']]=r['nativeLocalShapeWeights']
    rr={'case':case,'actualAuthorTarget':t,'oracleRepresentationFloor':floor(P,PT),'arms':{},'views':{},'actualNativeStates':{}}
    for n,q in models.items():
        if n!='target':rr['arms'][n]={'trueRestGeometry':norm_metric(q,PT),'trueMovedTargetGeometry':norm_metric(q[moved],PT[moved])}
    for y in TRAIN+HELD:
        vs={n:held_view(p,y)for n,p in models.items()}
        sourceRGB,sm,sd,sw=vs['target']
        v={'angle':y,'held':y in HELD,'metrics':{},'actualRGBSHA':{}}
        for n,(rgb,ma,dep,wi)in vs.items():
            if n!='target':v['metrics'][n]=score(sm,ma,sd,dep)
            fn=E/f'{case}-{n}-{y}.png'
            if fn.exists():
                import io
                b=io.BytesIO();Image.fromarray(rgb).save(b,format='PNG');assert b.getvalue()==fn.read_bytes()
            else:Image.fromarray(rgb).save(fn)
            v['actualRGBSHA'][n]=sha(fn)
        rr['views'][str(y)]=v
        if y in (0,90,35,145):
            b=vs['B'];img=b[0].copy();img[b[3]]=[125,72,30];ed=sm&~cv2.erode(sm.astype('u1'),np.ones((3,3),np.uint8)).astype(bool);img[ed]=[222,31,67]
            board.append((f'{targetKey}  {y:+d}° {"held" if y in HELD else "train"}',[sourceRGB,vs['A'][0],vs['B'][0],img]))
    # Actual standard original GLB native controls, real pose samples in unchanged source rig.
    for state,clip,tm in states:
        actual={n:native(nativeWeights[n],clip,tm)for n in ['target','A','B']}
        pp={n:pairs(q)for n,q in actual.items()};de={n:deg_ids(q,FF)for n,q in actual.items()}
        r={'source':{'strictPairs':len(pp['target']),'degenerate':len(de['target'])},'arms':{}}
        for n in ('A','B'):
            novel=pp[n]-pp['target'];nd=de[n]-de['target'];v={'nativePoseGeometryVsActualAuthor':norm_metric(actual[n],actual['target']),
                'strictPairs':len(pp[n]),'newStrictPairIDs':sorted(novel),'removedStrictPairCount':len(pp['target']-pp[n]),'newDegenerateFaceIDs':sorted(nd),'allDegenerate':len(de[n])}
            if state=='rest':v['actualNativeRestVsFrozenDoubleGeometry']=norm_metric(actual[n],models[n][ids])
            r['arms'][n]=v
        if state=='rest':r['source']['actualNativeRestVsAuthorDoubleGeometry']=norm_metric(actual['target'],PT[ids])
        rr['actualNativeStates'][state]=r
        if state!='rest':
            actual_imgs=[]
            for n,q in actual.items():
                cam=camera(35);hit,bc,dep=raster(cam(q),FF,cam.size,one_sided=False);actual_imgs.append(clay(q,FF,hit,cam))
            poseboard.append((f'{targetKey} {state}, actual GLB 35°',actual_imgs))
        print(case,state,'original pairs',r['source']['strictPairs'],'novel A/B',len(r['arms']['A']['newStrictPairIDs']),len(r['arms']['B']['newStrictPairIDs']),'rms',round(r['arms']['A']['nativePoseGeometryVsActualAuthor']['rmsMM'],4),round(r['arms']['B']['nativePoseGeometryVsActualAuthor']['rmsMM'],4),flush=True)
    for n,r in rr['arms'].items():
        q=[rr['views'][str(y)]['metrics'][n]for y in HELD]
        r['heldMeanIoU']=float(np.mean([z['IoU']for z in q]));r['heldMinIoU']=min(z['IoU']for z in q)
        r['heldMeanDepthMAEMM']=float(np.mean([z['actualCommonDepthMAEMM']for z in q]))
        r['heldMeanContourPx']=float(np.mean([z['symmetricContourPx']for z in q]))
    allrows.append(rr)
    print(case,'oracle floor',rr['oracleRepresentationFloor']['best']['class'],rr['oracleRepresentationFloor']['best']['trueRMS']['rmsMM'],'rest A/B',[rr['arms'][n]['trueRestGeometry']['rmsMM']for n in 'AB'],flush=True)

agg={}
for n in 'AB':
    r=[c['arms'][n]for c in allrows];statesRows=[c['actualNativeStates'][s]['arms'][n]for c in allrows for s,_,_ in states]
    restReadback=[c['actualNativeStates']['rest']['arms'][n]['actualNativeRestVsFrozenDoubleGeometry']['maxMM']for c in allrows]
    sourceReadback=[c['actualNativeStates']['rest']['source']['actualNativeRestVsAuthorDoubleGeometry']['maxMM']for c in allrows]
    scalars=[z['actualScalarCount']for c in frozen['actualCases']for z in c['arms']if z['arm']==n]
    g={'meanRestRMSMM':float(np.mean([z['trueRestGeometry']['rmsMM']for z in r])),'maxRestRMSMM':max(z['trueRestGeometry']['rmsMM']for z in r),'maxMovedRMSMM':max(z['trueMovedTargetGeometry']['rmsMM']for z in r),
       'heldMeanIoU':float(np.mean([z['heldMeanIoU']for z in r])),'heldMinIoU':min(z['heldMinIoU']for z in r),'heldMeanDepthMM':float(np.mean([z['heldMeanDepthMAEMM']for z in r])),'heldMeanContourPx':float(np.mean([z['heldMeanContourPx']for z in r])),
       'maxNativePoseRMSMM':max(z['nativePoseGeometryVsActualAuthor']['rmsMM']for z in statesRows),'totalNovelStrictPairOccurrences':sum(len(z['newStrictPairIDs'])for z in statesRows),'maxNovelStrictPairIDs':max(len(z['newStrictPairIDs'])for z in statesRows),
       'totalNovelDegenerateOccurrences':sum(len(z['newDegenerateFaceIDs'])for z in statesRows),'maxActualNativeRestVsFrozenMM':max(restReadback+sourceReadback),'actualScalarCountPerCase':scalars}
    g['gates']={'allRestRMSMax3mm':g['maxRestRMSMM']<=3,'allMovedRMSMax4mm':g['maxMovedRMSMM']<=4,'heldIoU':g['heldMeanIoU']>=.985 and g['heldMinIoU']>=.97,'heldDepth':g['heldMeanDepthMM']<=3,'nativePose':g['maxNativePoseRMSMM']<=4,'noNovelStrictOrDegenerate':g['totalNovelStrictPairOccurrences']==0 and g['totalNovelDegenerateOccurrences']==0,'nativeExactReadback':g['maxActualNativeRestVsFrozenMM']<.01}
    agg[n]=g
A,B=agg['A'],agg['B']
relative={'observationCountReduction60Percent':sum(B['actualScalarCountPerCase'])<=.4*sum(A['actualScalarCountPerCase']),'meanRestRMSNoninferior':B['meanRestRMSMM']<=A['meanRestRMSMM']+.5,'heldDepthNoninferior':B['heldMeanDepthMM']<=A['heldMeanDepthMM']+.5,'heldIoUNoninferior':B['heldMeanIoU']>=A['heldMeanIoU']-.003,'nativePoseNoninferior':B['maxNativePoseRMSMM']<=A['maxNativePoseRMSMM']+.5,'novelPairNoninferior':B['totalNovelStrictPairOccurrences']<=A['totalNovelStrictPairOccurrences'],'BAllAbsolute':all(B['gates'].values())}
out={'protocolSHA':sha(D/'protocol.md'),'candidateFreezeSHA':sha(D/'results/candidate-freeze.json'),'authorTargetLockSHA':sha(D/'truth-private/author-targets.json'),
     'actualNativeGLBSourceSHA':sha(GLB),'actualNativeSourceReadback':{'originalV':len(P),'rawAttributeV':len(sourceid),'physicalUsedV':len(ids),'triangles':len(F),'all98NativeShapePNExact':True,'all4UVExact':True,'sourceNormalPositionIndexExact':True,'jointCount':60,'inverseBindExact':True,'sourceCommonNaNWeightRepair':rep,'repairedSourceWeightMaxReadbackError':Werr,'sourceNativeEncoderWeightSlotsByteExact':True,'actualOriginalClip':'Combined_L'},
     'actualCases':allrows,'aggregate':agg,'relativeGates':relative,'boards':{},'actualWallEvaluatorSec':time.perf_counter()-T0,
     'scope':'Actual source native headless body 3 authored stored global key targets omitted from regional fit prior. Exact calibrated ordinary source RGB mask only, sparse vs dense. Oracle representation floor read after freeze. Same original private standard GLB actually posed with local parameter overrides, no new export or continuous animation/whole role.'}
# Flush actual numeric evidence before any presentation dependency.
(D/'results/evaluation.json').write_text(json.dumps(out,indent=2))
drawboard(board,'actual-body-comparison.jpg',['Exact author','Dense A','Sparse B','B actual wire + source contour'],'Actual native body morphology · observed vs held (same calibrated camera)')
drawboard(poseboard,'actual-native-pose-comparison.jpg',['Exact author','Dense A','Sparse B'],'Actual original standard GLB with native local weights · same rig',cell=240)
# Actual train source measurements + overlays, no truth-derived semantic IDs in overlay.
measureboard=[]
for case,x in ob['actualSourceCases'].items():
    vs=[]
    for y,mode in [(0,'front'),(90,'profile')]:
        rgb=np.asarray(Image.open(D/f'observations/{case}-{y}.png')).copy()
        for s in stations('B')[mode]:
            aa=x['actualMeasuredEndpointsPx'][mode][str(s)];lo,hi=map(lambda z:int(round(z)),aa)
            cv2.line(rgb,(lo,s),(hi,s),(190,28,40),1);cv2.circle(rgb,(lo,s),2,(203,35,49),-1);cv2.circle(rgb,(hi,s),2,(203,35,49),-1)
        if y==0:
            for s in stations('B')['arm']:
                lo,hi=map(lambda z:int(round(z)),x['actualMeasuredEndpointsPx']['arm'][str(s)])
                cv2.line(rgb,(s,lo),(s,hi),(27,92,195),1)
        vs.append(rgb)
    measureboard.append((f'{case}: actual observed source endpoints only',vs))
drawboard(measureboard,'actual-sparse-measurement-board.jpg',['Front actual station bounds','Profile actual station bounds'],'Sparse B · 26 stations / 52 measured endpoints',cell=460)

out['boards']={k:sha(D/'results'/k)for k in ['actual-body-comparison.jpg','actual-native-pose-comparison.jpg','actual-sparse-measurement-board.jpg']}
(D/'results/evaluation.json').write_text(json.dumps(out,indent=2));print(json.dumps({'aggregate':agg,'relative':relative,'evalSec':out['actualWallEvaluatorSec']},indent=2),flush=True)
