"""Target native source shapes opened only after both immutable native candidates exist."""
from transfer import *
from render_views import Camera,raster,clay,visible_edges
from strict_crossing_gate import exact
from PIL import Image,ImageDraw,ImageFont
import collections
T0=time.perf_counter();freeze=json.loads((ROOT/'results/candidate-freeze.json').read_text());assert freeze['protocolSHA']==sha(ROOT/'protocol.md');assert freeze['sourceNeutralQualificationSHA']==sha(ROOT/'neutral-qualification.json');assert sha(ROOT/'candidate-private/associations.npz')==freeze['privateAssociationSHA'];AB={a:ROOT/f'candidate-private/{a}-transfer.glb'for a in 'AB'};assert all(sha(p)==freeze['arms'][a]['sha256']for a,p in AB.items());srcp=D/'Mobile-original-copy.glb';srcnp=D/'Mobile-source-private.npz';assert sha(srcp)==GLBPIN[1]and sha(srcnp)==NPZPIN[1];orig=PosedGLB(srcp);models={'truth':orig,**{a:PosedGLB(AB[a])for a in AB}};data=np.load(srcnp);P,F=data['P'],data['F'];ids,ii,rawF,p=source_rows(orig);assert np.array_equal(ids[rawF],F);assoc=np.load(ROOT/'candidate-private/associations.npz');nt=data['morph_names'].tolist();oldcount=len(p['targets']);assert oldcount==98;native0=state(orig,ii,ids);selected={k:assoc[k+'_one_ring']for k in KEYS};raw_source_support={k:assoc[k+'_support']for k in KEYS};allv=np.arange(len(P));left=np.flatnonzero(P[:,0]>.39);right=np.flatnonzero(P[:,0]<-.39);armroi=F[:,0]>=0;armroi=(P[F,0]>.28).all(1);assert armroi.any();armv=np.unique(F[armroi]);
for arm,m in models.items():
    if arm=='truth':continue
    s,j,FF,pp=source_rows(m);assert np.array_equal(ids,s)and np.array_equal(rawF,FF)and np.array_equal(native0,state(m,j,s));assert all(m.doc.get(x)==orig.doc.get(x)for x in ('nodes','skins','animations','materials','images','textures','extensions','samplers','scenes'));assert pp['attributes']==p['attributes']and pp['indices']==p['indices']and pp['targets'][:oldcount]==p['targets'] and m.doc['meshes'][0]['extras']['targetNames'][:oldcount]==nt;assert all(np.array_equal(m.array(va),orig.array(p['attributes'][a]))for a,va in pp['attributes'].items());assert m.doc['bufferViews'][:len(orig.doc['bufferViews'])]==orig.doc['bufferViews'] and m.doc['accessors'][:len(orig.doc['accessors'])]==orig.doc['accessors']
# Independent true original target author functions now opened for evaluation, with exact original native RAW readback.
truth={};actual_support={}
for k in KEYS:
    j=nt.index(k);d=np.asarray(data['morphP'][j],float);dn=np.asarray(data['morphN'][j]);assert np.array_equal(orig.array(p['targets'][j]['POSITION']),d[ids].astype('<f4'));nactive=np.flatnonzero(np.linalg.norm(d,axis=1)>1e-7);assert len(nactive)>0;actual_support[k]=nactive;truth[k]={'nativeKeyIndex':j,'actualTargetNativeDPHash':hasharr(d),'actualNativeActiveV':len(nactive),'actualNativeMaxMM':float(np.linalg.norm(d,axis=1).max()*1000),'actualNativeOutsideSourceSupportActiveV':len(np.setdiff1d(nactive,raw_source_support[k])),'actualNativeOutsideSourceOneRingActiveV':len(np.setdiff1d(nactive,selected[k]))}
dump(ROOT/'truth-private/author-target-motion-lock.json',truth)
POSES={'rest':(None,0.),'curl-held':('Finger_L_curl',.91),'combined-held':('Combined_L',.82)};VIEWS=((0,0),(35,0),(-45,0),(90,0),(0,75));neutral={n:state(orig,ii,ids,clip,t)for n,(clip,t)in POSES.items()};CAM={}
for n in ('rest','curl-held'):
    q=neutral[n][armv];center=(q.min(0)+q.max(0))/2;span=float(np.ptp(q,axis=0).max()*1.15);CAM[n]=[Camera(center,span,a,b,(320,320))for a,b in VIEWS]

def pose(name,k,w,clip,t):
    m=models[name];qkey=k if name=='truth'else'Animake_transfer_'+k;return state(m,ii,ids,clip,t,{qkey:w})
def metric(a,b,v):
    e=np.linalg.norm(a[v]-b[v],axis=1)*1000
    if len(e)==0:return None
    return {'N':len(e),'RMSMM':float(np.sqrt(np.mean(e*e))),'p95MM':float(np.percentile(e,95)),'maxMM':float(e.max())}
cache={};cache_calls=[]
def physical(q):
    h=hasharr(q)
    if h in cache:cache_calls.append({'PBytesSHA':h,'exactReuse':True});return cache[h]
    z=set(map(tuple,exact(q,F,np.ones(len(F),bool)).tolist()));r=q[F];deg=set(np.where(np.linalg.norm(np.cross(r[:,1]-r[:,0],r[:,2]-r[:,0]),axis=1)<1e-12)[0].tolist());cache[h]=(z,deg);cache_calls.append({'PBytesSHA':h,'exactReuse':False});return z,deg

def counts(z,chosen):
    return {'withinSourceSupport':int(sum(chosen[i]and chosen[j]for i,j in z)),'supportVsOther':int(sum(chosen[i]!=chosen[j]for i,j in z)),'outsideSupport':int(sum(not chosen[i]and not chosen[j]for i,j in z))}
def render(q,cam,wire=False):
    xy=cam(q);hit,bar,dep=raster(xy,F,cam.size,one_sided=False);ok=hit>=0;roi=np.zeros(ok.shape,bool);roi[ok]=armroi[hit[ok]];im=clay(q,F,hit,cam)
    if wire:im[visible_edges(xy,F,dep,cam.span*.0009)]=[63,82,97]
    return roi,dep,im
rows=[];board=[];details=[];files={};H=ROOT/'truth-private';PH=np.all(np.isfinite(P),axis=1)
for k in KEYS:
    local=selected[k];chosen=np.isin(F,local).any(1);l=np.intersect1d(left,local);r=np.intersect1d(right,local);out=np.setdiff1d(allv,local)
    for w in (.25,.5,.75,1.):
        for pn,(clip,tm)in POSES.items():
            q={n:pose(n,k,w,clip,tm)for n in models};ref=q['truth'];z0,d0=physical(ref);rr={'key':k,'weight':w,'pose':pn,'clip':clip,'time':tm,'actualTargetPoseSHA':hasharr(ref),'actualNativeStrictPairCount':len(z0),'actualNativeStrictPairRegion':counts(z0,chosen),'actualNativeDegenerateCount':len(d0),'actualTargetOutsideSourceSupport':metric(ref,neutral[pn],out),'arms':{}}
            for arm in AB:
                v=q[arm];z,d=physical(v);new=z-z0;rr['arms'][arm]={'actualPoseSHA':hasharr(v),'error':{'sourceDerivedOneRing':metric(v,ref,local),'global':metric(v,ref,allv),'leftHand':metric(v,ref,l),'rightHand':metric(v,ref,r),'actualTargetActive':metric(v,ref,actual_support[k])},'actualStrictPairCount':len(z),'actualNewStrictPairCount':len(new),'actualNewStrictPairRegion':counts(new,chosen),'actualDegenerateCount':len(d),'actualNewDegenerateCount':len(d-d0),'newStrictFaceIDsSHA':hasharr(np.asarray(sorted(new),int).reshape(-1,2)),'nativeCandidateOutsideStudyShapeMaxMM':float(np.linalg.norm(v[out]-neutral[pn][out],axis=1).max()*1000),'held':[]}
            if w==1. and pn in CAM:
                for vid,cam in enumerate(CAM[pn]):
                    mm,dep,im=render(ref,cam);npx=int(mm.sum());imgs=[im];
                    for arm in AB:
                        m2,d2,im2=render(q[arm],cam);common=mm&m2;union=mm|m2;nr=int(common.sum());rr['arms'][arm]['held'].append({'yaw':cam.yaw,'pitch':cam.pitch,'actualTargetVisibleLeftArmPixels':npx,'candidateVisibleLeftArmPixels':int(m2.sum()),'commonPixels':nr,'eligible':npx>=20,'IoU':float(nr/union.sum())if union.any()else None,'commonVisibleDepthMAEMM':float(np.mean(abs(dep[common]-d2[common]))*1000)if nr else None,'sourceMaskSHA':hasharr(mm),'candidateMaskSHA':hasharr(m2)});imgs.append(im2)
                    for n,imx in zip(models,imgs):
                        fn=H/f'{k}-{pn}-{vid}-{n}-clay.png';Image.fromarray(imx).save(fn);files[fn.name]=sha(fn)
                    if vid in (0,4):board.append((k+' | '+pn+' | yaw '+str(cam.yaw)+' pitch '+str(cam.pitch),imgs))
                    if vid==4 and pn=='curl-held':
                        details.append((k+' | held curl wire',[render(q[a],cam,True)[2]for a in models]))
            rows.append(rr);print(k,w,pn,'truth baseline',len(z0),{a:(round(rr['arms'][a]['error']['sourceDerivedOneRing']['RMSMM'],5),rr['arms'][a]['actualNewStrictPairCount'])for a in AB},flush=True)

def board_make(rows,title,p):
    cw=275;ch=225;im=Image.new('RGB',(cw*3+30,75+len(rows)*(ch+30)),'#edf0f4');d=ImageDraw.Draw(im);f=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',19);s=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',14);d.text((10,10),title,font=f,fill='#22354a');
    for j,v in enumerate(('Actual Mobile author native','A: neutral closest triangle','B: native-pose-aware closest')):d.text((10+j*cw,42),v,font=s,fill='#293947')
    for i,(k,ims)in enumerate(rows):
        y=74+i*(ch+30);d.text((10,y),k,font=s,fill='#293947')
        for j,z in enumerate(ims):
            x=Image.fromarray(z);x.thumbnail((cw-8,ch));im.paste(x,(10+j*cw+(cw-x.width)//2,y+22))
    im.save(p,quality=91)
board_make(board,'Q9/e35  |  actual native source vs true transferred shape endpoints',ROOT/'results/actual-held-shape-comparison.jpg');board_make(details,'Q9/e35  |  actual held native curl topology',ROOT/'results/actual-held-native-wire.jpg')
agg={}
for arm in AB:
    r=[q['arms'][arm]for q in rows];end=[q['arms'][arm]for q in rows if q['weight']==1. and q['pose']=='rest'];held=[a for q in r for a in q['held']if a['eligible']];iou=[z['IoU']or 0. for z in held];de=[z['commonVisibleDepthMAEMM']for z in held if z['commonVisibleDepthMAEMM']is not None];m={'actualStateCount':len(r),'endpointMeanSupportRMSMM':float(np.mean([q['error']['sourceDerivedOneRing']['RMSMM']for q in end])),'endpointWorstSupportRMSMM':max(q['error']['sourceDerivedOneRing']['RMSMM']for q in end),'endpointWorstSupportP95MM':max(q['error']['sourceDerivedOneRing']['p95MM']for q in end),'worstAllStateSupportRMSMM':max(q['error']['sourceDerivedOneRing']['RMSMM']for q in r),'worstAllStateSupportP95MM':max(q['error']['sourceDerivedOneRing']['p95MM']for q in r),'worstTrueTargetActiveRMSMM':max(q['error']['actualTargetActive']['RMSMM']for q in r),'worstTrueTargetActiveP95MM':max(q['error']['actualTargetActive']['p95MM']for q in r),'meanEligibleHeldIoU':float(np.mean(iou))if iou else None,'meanHeldCommonDepthMAEMM':float(np.mean(de))if de else None,'actualEligibleHeldCount':len(held),'commonHeldCount':len(de),'actualSourceVisibleMissingCount':int(sum(q['candidateVisibleLeftArmPixels']==0 for q in held)),'newStrictPairOccurrences':sum(q['actualNewStrictPairCount']for q in r),'newDegenerateOccurrences':sum(q['actualNewDegenerateCount']for q in r),'nativeOutsideStudyMaxMM':max(q['nativeCandidateOutsideStudyShapeMaxMM']for q in r)}
    m['gates']={'nativeRestAndAssociationExact':freeze['arms'][arm]['nativeOriginalAttrsIndicesRigClipsExact']and freeze['arms'][arm]['newNativeReadbackExact']and freeze['calls'][arm]['independentExhaustiveMaxDiffM']<1e-10,'endpointSupport':m['endpointWorstSupportRMSMM']<=1 and m['endpointWorstSupportP95MM']<=2,'allSampledSupport':m['worstAllStateSupportRMSMM']<=1 and m['worstAllStateSupportP95MM']<=2,'heldIoUAndDepth':len(de)==len(held)>0 and m['meanEligibleHeldIoU']>=.97 and m['meanHeldCommonDepthMAEMM']<=1 and m['actualSourceVisibleMissingCount']==0,'noNewStrictOrDegenerate':m['newStrictPairOccurrences']==0 and m['newDegenerateOccurrences']==0,'actualTargetActiveSupport':m['worstTrueTargetActiveRMSMM']<=1 and m['worstTrueTargetActiveP95MM']<=2};agg[arm]=m
A,B=agg['A'],agg['B'];ac,bc=freeze['calls']['A'],freeze['calls']['B'];rel={'BEndpointImprovementOrNoninferiority':B['endpointMeanSupportRMSMM']<=(.9*A['endpointMeanSupportRMSMM']if A['endpointMeanSupportRMSMM']>.25 else A['endpointMeanSupportRMSMM']+.10),'BVisibleIoUNoninferiority':B['meanEligibleHeldIoU']>=A['meanEligibleHeldIoU']-.01,'BDepthNoninferiority':B['meanHeldCommonDepthMAEMM']<=A['meanHeldCommonDepthMAEMM']+.10,'BPhysicalNoninferiority':B['newStrictPairOccurrences']<=A['newStrictPairOccurrences']and B['newDegenerateOccurrences']<=A['newDegenerateOccurrences'],'BRestAndMotionAssociationNoninferiority':bc['neutralRestP95MM']<=ac['neutralRestP95MM']+.5 and bc['actualMotionSignatureRMSMM']<=ac['actualMotionSignatureRMSMM']+.01,'BAllAbsolute':all(B['gates'].values())};out={'protocolSHA':freeze['protocolSHA'],'candidateFreezeSHA':sha(ROOT/'results/candidate-freeze.json'),'actualTargetTruthLockSHA':sha(H/'author-target-motion-lock.json'),'nativeActualAuthorTargetSource':truth,'poseRoster':POSES,'camera':{k:[c.describe()for c in v]for k,v in CAM.items()},'actualGlobalPhysicalT':len(F),'heldActualLeftArmRoiT':int(armroi.sum()),'baselineNativeStrictPairMinMax':[min(q['actualNativeStrictPairCount']for q in rows),max(q['actualNativeStrictPairCount']for q in rows)],'sourceRelativeStateRows':rows,'aggregate':agg,'relativeGates':rel,'actualPhysicalCacheCalls':len(cache_calls),'actualDistinctPhysicalCalls':len(cache),'actualRenderedPrivateFileSHA':files,'actualBoardSHA':{f.name:sha(f)for f in (ROOT/'results').glob('*.jpg')},'actualEvaluatorSec':time.perf_counter()-T0};dump(ROOT/'results/evaluation.json',out);print(json.dumps({'aggregate':agg,'relative':rel,'actualEvaluatorSec':out['actualEvaluatorSec']},indent=2),flush=True)
