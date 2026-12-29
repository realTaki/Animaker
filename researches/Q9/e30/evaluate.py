"""Actual source truth/new held views and actual existing native GLB rig after frozen fit.
Exact-coordinate cache only, no extra fitting or invented geometry.
"""
from hand_model import *
from base.qa.posed_glb import PosedGLB
from base.qa.strict_crossing_gate import exact
from PIL import ImageDraw,ImageFont
import time
T0=time.perf_counter()
S=Path('${ANIMAKE_SIROINO_BUDGET_STUDY}/PC-source-private.npz');GLB=Path('${ANIMAKE_SIROINO_BUDGET_STUDY}/PC-original-copy.glb')
assert sha(S)=='0f3c04fd75dedd1685e6710afc5fcc9523c42528750325708332d44f1af488f3'and sha(GLB)=='00bef6f5b2e095a557ebab89c50f56a558ca7c3236210f55f67135c081292029'
fr=json.loads((D/'results/candidate-freeze.json').read_text());ob=json.loads((D/'observations/observation-lock.json').read_text())
assert fr['protocolSHA']==sha(D/'protocol.md')and fr['observationLockSHA']==sha(D/'observations/observation-lock.json')and ob['privateAuthorTargetLockSHA']==sha(D/'truth-private/author-target-lock.json')
truth=json.loads((D/'truth-private/author-target-lock.json').read_text());prior=np.load(D/'prior-private/local-only.npz');a=np.load(S);P,F,G=prior['P'],prior['F'],prior['D'];assert np.array_equal(P,a['P'])and np.array_equal(F,a['F'])
sel=P[F,0].min(1)>=.32;local=np.unique(F[sel]);nativeSupport=np.unique(np.where(np.linalg.norm(G,axis=2)>1e-7)[1]);outside=np.setdiff1d(np.arange(len(P)),nativeSupport)
# Actual original standard GLB source, all source native slots exact including known original source repair.
src=PosedGLB(GLB);prim=src.doc['meshes'][0]['primitives'][0];at=prim['attributes'];sid=src.array(at['_SOURCE_VERTEX_ID']).ravel().astype(int);I=src.array(prim['indices']).reshape(-1,3).astype(int);assert np.array_equal(sid[I],F)
assert np.array_equal(src.array(at['POSITION']),P[sid].astype('f4'))and np.array_equal(src.array(at['NORMAL'])[I],a['N'].astype('f4'))
for i in range(4):assert np.array_equal(src.array(at[f'TEXCOORD_{i}'])[I],a['UV'][:,:,i].astype('f4'))
assert src.doc['meshes'][0]['extras']['targetNames']==a['morph_names'].tolist()
for j,t in enumerate(prim['targets']):assert np.array_equal(src.array(t['POSITION']),a['morphP'][j,sid].astype('f4'))and np.array_equal(src.array(t['NORMAL']),a['morphN'][j,sid].astype('f4'))
assert np.array_equal(src.array(src.doc['skins'][0]['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1),np.linalg.inv(a['bind']).astype('f4'))
assert src.doc['skins'][0]['joints']==list(range(60))
W=a['W'].copy();valid=np.isfinite(W).all(1);repaired=[]
for v in np.where(~valid)[0]:
    assert np.isnan(W[v]).all();u=np.unique(F[(F==v).any(1)]);j=u[valid[u]];k=int(j[np.argmin(np.linalg.norm(P[j]-P[v],axis=1))]);W[v]=W[k];repaired.append([int(v),k])
JE=np.zeros((len(sid),4),'<u2');WE=np.zeros((len(sid),4),'<f4')
for i,v in enumerate(sid):
    z=np.where(W[v]>0)[0];z=z[np.argsort(-W[v,z],kind='stable')];JE[i,:len(z)]=z;WE[i,:len(z)]=W[v,z];WE[i]/=WE[i].sum()
assert np.array_equal(src.array(at['JOINTS_0']),JE)and np.array_equal(src.array(at['WEIGHTS_0']),WE.astype(float))
ids,first,rev=np.unique(sid,return_index=True,return_inverse=True);FF=rev[I];assert np.array_equal(ids[FF],F)
locPose=np.flatnonzero(np.isin(ids,local))
def native(weight,clip=None,tm=0.):
    q=src.parts(morphs=weight,clip=clip,time=tm)[0].points
    assert np.isfinite(q).all()and abs(q-q[first][rev]).max()<1e-10
    return q[first]
def metric(q,t):
    e=np.linalg.norm(q-t,axis=1)*1000
    return {'N':len(e),'RMSMM':float(np.sqrt(np.mean(e*e))),'p95MM':float(np.percentile(e,95)),'maxMM':float(e.max())}
def phash(p):return hashlib.sha256(np.ascontiguousarray(p).tobytes()).hexdigest()
phys_cache={};phys_calls=[]
def physical(q):
    h=phash(q)
    if h in phys_cache:
        phys_calls.append({'actualPBytesSHA':h,'reusedExactBytes':True});return phys_cache[h]
    z=set(map(tuple,exact(q,FF,sel).tolist()));tt=q[FF[sel]];ar=np.linalg.norm(np.cross(tt[:,1]-tt[:,0],tt[:,2]-tt[:,0]),axis=1);g=set(np.flatnonzero(sel)[ar<1e-12].tolist())
    c=(z,g);phys_cache[h]=c;phys_calls.append({'actualPBytesSHA':h,'reusedExactBytes':False});return c
def cnt(p):return {'localSelf':int(sum(bool(sel[i]) and bool(sel[j]) for i,j in p)),'localVsContext':int(sum(bool(sel[i])!=bool(sel[j]) for i,j in p))}
HELD=[(0.,35.),(0.,-45.),(22.,55.),(-25.,20.),(0.,-90.)]
H=D/'results/held';H.mkdir(exist_ok=True);render_cache={};render_receipts=[]
def render_held(q,y,p):
    k=(phash(q),y,p)
    if k in render_cache:
        render_receipts.append({'PBytesSHA':k[0],'yaw':y,'pitch':p,'reusedExactBytes':True});return render_cache[k]
    c=Camera(GAUGE['B'][0],GAUGE['B'][1],y,p,SIZE);r=render(q,F,c,True);ok=r['hit']>=0;mask=np.zeros(ok.shape,bool);mask[ok]=sel[r['hit'][ok]];r['localMask']=mask
    render_cache[k]=r;render_receipts.append({'PBytesSHA':k[0],'yaw':y,'pitch':p,'reusedExactBytes':False});return r
def save_rgb(p,im):
    if p.exists():
        import io
        b=io.BytesIO();Image.fromarray(im).save(b,format='PNG');assert b.getvalue()==p.read_bytes()
    else:Image.fromarray(im).save(p)
    return sha(p)
def score(a,b):
    x,y=a['localMask'],b['localMask'];c=x&y;u=x|y
    er=lambda z:z&~cv2.erode(z.astype('u1'),np.ones((3,3),np.uint8)).astype(bool)
    xe,ye=er(x),er(y);dt=lambda z:cv2.distanceTransform((~z).astype('u1'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    return {'localVisibleMaskIoU':float(c.sum()/u.sum()),'localVisibleCommonDepthMAEMM':float(abs(a['dep'][c]-b['dep'][c]).mean()*1000),'localVisibleContourPx':float((dt(ye)[xe].mean()+dt(xe)[ye].mean())/2),'localSourceVisiblePixels':int(x.sum()),'localCandidateVisiblePixels':int(y.sum()),'localCommonVisiblePixels':int(c.sum())}
def line(im,mask,color):
    e=mask&~cv2.erode(mask.astype('u1'),np.ones((3,3),np.uint8)).astype(bool);q=im.copy();q[e]=color;return q
def source_annotate(im,cam,meas,arm):
    p=Image.fromarray(im);d=ImageDraw.Draw(p);up=cam.target@cam.axes[1];s=512/cam.span
    for sta,x in meas.items():
        v=x['observedOuterLowHighTotalThicknessMM']
        if v is None:continue
        xx=256+(float(sta)-cam.target[0])*s;lo,hi=v[:2];a=256-(lo*.001-up)*s;b=256-(hi*.001-up)*s
        d.line((xx,b,xx,a),fill=(223,35,55),width=1)
    if arm=='A':
        l=int(256+(.33-cam.target[0])*s);r=int(256+(.615-cam.target[0])*s)+1
        ctr=np.array(GAUGE['B'][0]);cy=256-(ctr@cam.axes[1]-up)*s
        y0=max(0,int(cy-.12*s));y1=min(512,int(cy+.12*s))
        return np.asarray(p.crop((l,y0,r,y1)).resize((400,345),Image.Resampling.NEAREST))
    return np.asarray(p.resize((400,345)))
def board(rows,title,headers,name,cell=250,hcell=None):
    if not rows:return
    hh=cell if hcell is None else hcell
    im=Image.new('RGB',(len(headers)*cell+16,75+len(rows)*(hh+27)),(245,248,250));d=ImageDraw.Draw(im);font=lambda s:ImageFont.load_default(size=s)
    d.text((8,8),title,font=font(20),fill=(20,32,45))
    for j,t in enumerate(headers):d.text((8+j*cell,42),t,font=font(14),fill=(25,35,48))
    for i,(t,vs) in enumerate(rows):
        y=67+i*(hh+27);d.text((8,y),t,font=font(13),fill=(25,35,48))
        for j,x in enumerate(vs):
            a=Image.fromarray(x);a.thumbnail((cell,hh));im.paste(a,(8+j*cell,y+20))
    im.save(D/'results'/name,quality=91)
OBS=[];HB=[];PB=[];rows=[]
for c in fr['actualCases']:
    case=c['case'];t=truth[case]
    if not c['actualCaseQualified']:rows.append({'case':case,'actualCaseQualified':False,'scope':'Actual observation station abstain; no fit/held.'});continue
    fn=D/f'truth-private/{case}-P.npy';assert sha(fn)==t['actualTrueTargetSHA'];T=np.load(fn);assert np.array_equal(T,P+a['morphP'][a['morph_names'].tolist().index(t['nativeAuthorLocalKey'])])
    models={'source':T};weights={'source':{t['nativeAuthorLocalKey']:1.}}
    rr={'case':case,'actualCaseQualified':True,'actualAuthorTarget':t,'arms':{},'heldViews':{},'actualNativeStress':{}}
    mloc=local[np.linalg.norm(T[local]-P[local],axis=1)>1e-7]
    for z in c['arms']:
        n=z['arm'];fn=D/f'results/candidates-private/{case}-{n}-P.npy';assert sha(fn)==z['candidateSHA'];q=np.load(fn);assert np.array_equal(q,points(P,G,z['nativeKey'],z['strength']))
        models[n]=q;weights[n]={}if z['nativeKey']is None else{z['nativeKey']:z['strength']}
        rr['arms'][n]={'trueLocalGeometry':metric(q[local],T[local]),'trueMovedLocalGeometry':metric(q[mloc],T[mloc]),'trueAllNativeGeometry':metric(q,T),'nativeOutsideBasisSupportPExact':np.array_equal(q[outside],T[outside]),'actualTrainObservationDeltaRMSEMM':float(np.sqrt(z['actualFinalDataScore']))}
    for v in VIEWS:
        pp=[]
        for n in 'AB':
            a0=ob['actualCases'][case]['observations'][n][v];fn=D/f'observations/{case}-{n}-{v}.png';assert sha(fn)==a0['actualRGBSHA']
            im=np.asarray(Image.open(fn));pp.append(source_annotate(im,camera(n,v),a0['measurements'],n))
        OBS.append((f"{t['nativeAuthorLocalKey']} {v} same world station support",pp))
    for ind,(y,pitch)in enumerate(HELD):
        r={n:render_held(q,y,pitch)for n,q in models.items()}
        vh={'actualMaskViewMetric':{},'actualRenderedRGBReceipt':{},'actualKnownCamera':[y,pitch]}
        imageFile={}
        for n,z in r.items():
            h=phash(models[n])
            if h not in imageFile:
                fn=H/f'{case}-{n}-{ind}.png';imageFile[h]={'path':str(fn.relative_to(D)),'actualRGBSHA':save_rgb(fn,z['rgb'])}
            vh['actualRenderedRGBReceipt'][n]={**imageFile[h],'exactPBytesSHA':h,'sharedSourceExactP':h==phash(T)}
            if n!='source':vh['actualMaskViewMetric'][n]=score(r['source'],z)
        rr['heldViews'][str(ind)]=vh
        if ind in (0,2):
            B=r['B']['rgb'].copy();B[r['B']['wire']]=[116,70,30];B=line(B,r['source']['localMask'],[223,35,65])
            HB.append((f"{t['nativeAuthorLocalKey']} held yaw {y:+g} pitch {pitch:+g}",[r['source']['rgb'],r['A']['rgb'],r['B']['rgb'],B]))
    for sta,clip,tm in [('rest',None,0.),('FingerCurlHalf','Finger_L_curl',.5),('FingerCurlFull','Finger_L_curl',1.)]:
        NP={n:native(w,clip,tm)for n,w in weights.items()}
        tr,td=physical(NP['source']);z={'actualAuthorSourcePairs':cnt(tr),'actualSourceDegenerate':len(td),'arms':{}}
        if sta=='rest':z['nativeAuthorRestVsTrueDouble']=metric(NP['source'],T[ids])
        for n in 'AB':
            p1,d1=physical(NP[n]);nov=p1-tr
            d={'actualLocalNativePoseRMS':metric(NP[n][locPose],NP['source'][locPose]),'actualStrictPairs':cnt(p1),'newVsAuthorPairIDs':sorted(nov),'newPairCategories':cnt(nov),'newLocalDegenerateFaceIDs':sorted(d1-td),'actualNativePByteEqualToAuthor':phash(NP[n])==phash(NP['source'])}
            if sta=='rest':d['actualNativeRestVsFrozenDouble']=metric(NP[n],models[n][ids])
            z['arms'][n]=d
        rr['actualNativeStress'][sta]=z
        if sta!='rest':
            panel=[]
            for n in ('source','A','B'):
                q=NP[n];cam=Camera(GAUGE['B'][0],GAUGE['B'][1],0,55,SIZE);h,bc,dep=raster(cam(q),FF,cam.size,one_sided=False);panel.append(clay(q,FF,h,cam))
            PB.append((f"{t['nativeAuthorLocalKey']} actual {sta}",panel))
        print(case,sta,'source',z['actualAuthorSourcePairs'],'new A/B',len(z['arms']['A']['newVsAuthorPairIDs']),len(z['arms']['B']['newVsAuthorPairIDs']),flush=True)
    for n,r in rr['arms'].items():
        v=[z['actualMaskViewMetric'][n]for z in rr['heldViews'].values()]
        r.update({'heldMeanLocalMaskIoU':float(np.mean([x['localVisibleMaskIoU']for x in v])),'heldMinLocalMaskIoU':min(x['localVisibleMaskIoU']for x in v),'heldMeanCommonLocalDepthMM':float(np.mean([x['localVisibleCommonDepthMAEMM']for x in v])),'heldMeanLocalContourPx':float(np.mean([x['localVisibleContourPx']for x in v]))})
    rows.append(rr)
qrows=[c for c in rows if c['actualCaseQualified']]
agg={}
for n in 'AB':
    v=[r['arms'][n]for r in qrows];states=[r['actualNativeStress'][s]['arms'][n]for r in qrows for s in ['rest','FingerCurlHalf','FingerCurlFull']]
    rb=[r['actualNativeStress']['rest']['arms'][n]['actualNativeRestVsFrozenDouble']['maxMM']for r in qrows]+[r['actualNativeStress']['rest']['nativeAuthorRestVsTrueDouble']['maxMM']for r in qrows]
    q={'actualQualifiedCases':len(v),'meanTrueLocalRMSMM':float(np.mean([r['trueLocalGeometry']['RMSMM']for r in v])),'maxTrueLocalRMSMM':max(r['trueLocalGeometry']['RMSMM']for r in v),'maxMovedLocalRMSMM':max(r['trueMovedLocalGeometry']['RMSMM']for r in v),
       'heldMeanLocalMaskIoU':float(np.mean([r['heldMeanLocalMaskIoU']for r in v])),'heldMinLocalMaskIoU':min(r['heldMinLocalMaskIoU']for r in v),'heldMeanCommonLocalDepthMM':float(np.mean([r['heldMeanCommonLocalDepthMM']for r in v])),
       'maxNativePoseLocalRMSMM':max(r['actualLocalNativePoseRMS']['RMSMM']for r in states),'novelStrictPairOccurrences':sum(len(r['newVsAuthorPairIDs'])for r in states),'novelDegenerateOccurrences':sum(len(r['newLocalDegenerateFaceIDs'])for r in states),'maxNativeRestReadbackMM':max(rb),'allOutsideNativeSupportExact':all(r['nativeOutsideBasisSupportPExact']for r in v)}
    q['gates']={'trueLocalAndMovedRMS':q['maxTrueLocalRMSMM']<=.75 and q['maxMovedLocalRMSMM']<=1,'heldMaskIoU':q['heldMeanLocalMaskIoU']>=.98 and q['heldMinLocalMaskIoU']>=.97,'heldCommonLocalDepth':q['heldMeanCommonLocalDepthMM']<=1,'nativeLocalPoseRMS':q['maxNativePoseLocalRMSMM']<=1,'noNovelStrictOrDegenerate':q['novelStrictPairOccurrences']==0 and q['novelDegenerateOccurrences']==0,'nativePreservationReadback':q['maxNativeRestReadbackMM']<.01 and q['allOutsideNativeSupportExact']};agg[n]=q
A,B=agg['A'],agg['B'];x=A['meanTrueLocalRMSMM']
relative={'RMSGainOrNoninferiority':B['meanTrueLocalRMSMM']<=(.7*x if x>.1 else x+.1),'heldDepthNoninferiority':B['heldMeanCommonLocalDepthMM']<=A['heldMeanCommonLocalDepthMM']+.1,'heldIoUNoninferiority':B['heldMeanLocalMaskIoU']>=A['heldMeanLocalMaskIoU']-.003,'nativePoseNoninferiority':B['maxNativePoseLocalRMSMM']<=A['maxNativePoseLocalRMSMM']+.1,'physicalNoninferiority':B['novelStrictPairOccurrences']<=A['novelStrictPairOccurrences'],'BAllAbsolute':all(B['gates'].values())}
out={'protocolSHA':sha(D/'protocol.md'),'candidateFreezeSHA':sha(D/'results/candidate-freeze.json'),'actualAuthorTargetLockSHA':sha(D/'truth-private/author-target-lock.json'),'actualOriginalNativeGLBSHA':sha(GLB),'actualNativeReadback':{'nativePAndOriginalIndexExact':True,'all98NativeMorphPNExact':True,'fourUVExact':True,'sourceCornerNExact':True,'nativeExactJWSwellSlots':True,'originalRepairedSourceWeightRows':repaired,'actual60BindInverseExact':True,'positiveLocalV':len(local),'positiveLocalT':int(sel.sum())},
     'actualCases':rows,'actualCohortEligible':len(qrows),'actualHeldCameraAngles':HELD,'aggregate':agg,'relativeGates':relative,'actualPhysicalCache':{'computedUnique':len(phys_cache),'reads':phys_calls},'actualHeldRenderCache':{'computedUnique':len(render_cache),'reads':render_receipts},'actualEvaluationNumericSec':time.perf_counter()-T0,'boards':{},'scope':'Actual source known CC0 original three local shape endpoints, same physical stations, actual independent resolution. Actual exact same-coordinate cache only; existing standard source native rig sample and source-relative local/context strict identities. No fit/new body model after freeze.'}
(D/'results/evaluation.json').write_text(json.dumps(out,indent=2))
board(OBS,'Actual ordinary RGB observations: low-resolution whole vs independent close capture',['Whole body image cropped for display only','Actual new calibrated local capture'],'actual-source-resolution-board.jpg',cell=405,hcell=350)
board(HB,'Actual new held native hand/forearm source and fits (exact-coordinate cache permitted)',['Exact native source','A whole-observed','B close-observed','B clay/wire & true boundary'],'actual-held-hand-board.jpg')
board(PB,'Actual same standard native GLB Finger_L_curl stress, source and fits',['Exact original author','A whole-observed','B close-observed'],'actual-native-finger-board.jpg',cell=290)
out['boards']={n:sha(D/'results'/n)for n in ['actual-source-resolution-board.jpg','actual-held-hand-board.jpg','actual-native-finger-board.jpg']}
(D/'results/evaluation.json').write_text(json.dumps(out,indent=2));print(json.dumps({'aggregate':agg,'relative':relative,'actualPhysicalComputed':len(phys_cache),'actualHeldComputed':len(render_cache),'numericSec':out['actualEvaluationNumericSec']},indent=2),flush=True)
