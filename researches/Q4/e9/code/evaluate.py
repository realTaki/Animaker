"""Independent held native target read only after immutable paired candidate hashes exist."""
from transfer import *
from render_views import Camera,raster,clay,visible_edges
from strict_crossing_gate import exact
from PIL import Image,ImageDraw,ImageFont
from scipy.spatial import cKDTree
T0=time.perf_counter();fr=json.loads((ROOT/'results/candidate-freeze.json').read_text());assert fr['protocolSHA']==sha(ROOT/'protocol.md') and fr['sourceNeutralQualificationSHA']==sha(ROOT/'neutral-qualification.json')
# Freeze check precedes first target author morph access.
path=D/(NAMES[1]+'.vrm');assert sha(path)==PIN[1];AB={x:ROOT/f'candidate-private/{x}-transfer.vrm'for x in ('A','B')};assert all(sha(AB[x])==fr['arms'][x]['sha256']for x in AB);assert sha(ROOT/'candidate-private/neutral-map-and-domain.npz')==fr['neutral_map_private_sha'];mapdata=np.load(ROOT/'candidate-private/neutral-map-and-domain.npz');MT=PosedGLB(path);models={'truth':MT,'A':PosedGLB(AB['A']),'B':PosedGLB(AB['B'])};P,N,UV,F,mps=array_model(MT);P0=np.asarray(MT.parts(only=('Face',))[0].points,float);Ffull=np.concatenate(F);pid=np.repeat(np.arange(len(F)),[len(z)for z in F]);B=mapdata['target_row'];W=mapdata['group'];Mat=mapdata['mapped_material'];sup=mapdata['source_support_target_rows'];one=mapdata['source_support_one_ring'];selected=np.isin(Ffull,one).any(1);outside=np.setdiff1d(np.arange(len(P0)),B);gg=[B[W==k]for k in np.unique(W)];seam=[B[W==k]for k in np.unique(W)if len(np.unique(Mat[W==k]))==2];skin=np.unique(F[3]);oral=np.unique(F[0]);support={'all':sup,'skin':np.intersect1d(skin,sup),'oral':np.intersect1d(oral,sup)}
# Native target expressions inaccessible to transfer.py; now explicitly record target authored data and support for evaluator only.
truthlock={k:{'nativeKey':NATIVE[k],'nativeAccessorSHA':hasharr(np.asarray(MT.array(mps[0]['targets'][i]['POSITION']),float))}for k,i in KEYS.items()};dump(ROOT/'truth-private/target-motion-lock.json',truthlock)
for x in AB:
    cand=models[x];assert np.array_equal(P0,cand.parts(only=('Face',))[0].points);cp=cand.doc['meshes'][0]['primitives'];assert all(x0['attributes']==x1['attributes']and x0['indices']==x1['indices']and x0['targets']==x1['targets'][:len(x0['targets'])]for x0,x1 in zip(mps,cp));assert cand.doc['nodes']==MT.doc['nodes'] and cand.doc['skins']==MT.doc['skins'] and cand.doc['materials']==MT.doc['materials'] and cand.doc['images']==MT.doc['images'] and cand.doc['extensions']==MT.doc['extensions'] and cand.doc.get('animations',[])==MT.doc.get('animations',[])

def pose(kind,k,w):
    m=models[kind];label=NATIVE[k]if kind=='truth'else'Animake_transfer_'+k;z=m.parts(only=('Face',),morphs={label:w});assert len(z)==len(F);assert all(np.array_equal(p.triangles,f)for p,f in zip(z,F))and all(np.array_equal(p.points,z[0].points)for p in z);return np.asarray(z[0].points,float)
def err(p,q,rows):
    e=np.linalg.norm(p[rows]-q[rows],axis=1)*1000;return {'N':len(rows),'RMSMM':float(np.sqrt(np.mean(e*e))),'p95MM':float(np.percentile(e,95)),'maxMM':float(e.max())}
def geomN(q):
    t=q[Ffull];cross=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);return unit(cross),np.linalg.norm(cross,axis=1)
def physical(q):
    # Only collapse physical paired rest groups if still coincident in actual posed surface.
    owner=np.arange(len(q));seams=[]
    for g in gg:
        if np.max(np.linalg.norm(q[g]-q[g[0]],axis=1))<=1e-7:owner[g]=g[0]
    for g in seam:seams.append(np.max(np.linalg.norm(q[g]-q[g[0]],axis=1))*1000)
    _,area=geomN(q);deg=set(np.where(selected&(area<1e-12))[0].tolist());z=set(map(tuple,exact(q,owner[Ffull],selected).tolist()));return z,deg,max(seams)
def counts(z):
    a=collections.Counter(tuple(sorted((int(pid[i]),int(pid[j]))))for i,j in z);return {f'{i}/{j}':int(k)for (i,j),k in sorted(a.items())}
CAMT=(P0[skin].min(0)+P0[skin].max(0))/2;SPAN=float(np.ptp(P0[skin],0)[1]*1.14);YAW=(180,135,225,90,270);CAMS={a:Camera(CAMT,SPAN,a,0,(320,320))for a in YAW};
def render(q,a):
    cam=CAMS[a];xyz=cam(q);hit,ba,dep=raster(xyz,Ffull,cam.size,one_sided=False);ok=hit>=0;op=np.zeros_like(ok);op[ok]=pid[hit[ok]]==0;cl=clay(q,Ffull,hit,cam);return op,dep,cl

def crop(q,cl,cam):
    # Fixed target-neutral source mouth domain; identical image crop across all arms and keys for a given camera.
    xy=cam(P0[oral])[:,:2];lo=np.maximum(np.floor(xy.min(0)-18),0).astype(int);hi=np.minimum(np.ceil(xy.max(0)+18),[320,320]).astype(int);return np.asarray(cl)[lo[1]:hi[1],lo[0]:hi[0]].copy()
rows=[];boards=[];fullboards=[];files={};private=ROOT/'truth-private';
for k in KEYS:
    for w in (.25,.5,.75,1.):
        q={n:pose(n,k,w)for n in models};ref=q['truth'];gt,deg,seam0=physical(ref);ng,area=geomN(ref);rr={'control':k,'weight':w,'actualTargetOutsideStudyMaxMM':float(np.linalg.norm(ref[outside]-P0[outside],axis=1).max()*1000),'actualTargetOutsideStudyActiveV':int(np.sum(np.linalg.norm(ref[outside]-P0[outside],axis=1)>1e-7)),'targetNativeStrictPairCount':len(gt),'targetNativeStrictPairByMaterial':counts(gt),'targetNativeDegenerateCount':len(deg),'targetNativeSharedSkinOralGapMM':float(seam0),'actualTargetPoseSHA':hasharr(ref),'arms':{}}
        for arm in AB:
            p=q[arm];z,d,s=physical(p);n,ar=geomN(p);v=selected&(area>1e-12)&(ar>1e-12);angle=np.degrees(np.arccos(np.clip(np.sum(n[v]*ng[v],axis=1),-1,1)));new=z-gt;rr['arms'][arm]={'nativeError':{x:err(p,ref,ii)for x,ii in support.items()},'nativeNewStrictPairCount':len(new),'nativeNewStrictPairByMaterial':counts(new),'actualStrictPairCount':len(z),'actualStrictPairByMaterial':counts(z),'nativeNewDegenerateCount':len(d-deg),'actualDegenerateCount':len(d),'actualSkinOralSeamGapMM':float(s),'targetOutsideCandidatePExact':np.array_equal(p[outside],P0[outside]),'sourceSupportFacetNormalP95Deg':float(np.percentile(angle,95)),'actualPoseSHA':hasharr(p),'held':[]}
        if w==1.:
            for aa in YAW:
                t,d,cl=render(ref,aa);refpx=int(t.sum());imgs=[cl];crops=[crop(ref,cl,CAMS[aa])];
                for arm in AB:
                    mm,dd,im=render(q[arm],aa);inter=t&mm;uu=(t|mm).sum();covered=int(inter.sum());elig=refpx>=20;z={'yaw':aa,'qualifiedVisibleActualTargetOralPixels':elig,'targetVisibleOralPixels':refpx,'candidateVisibleOralPixels':int(mm.sum()),'commonVisibleOralPixels':covered,'oralIoU':float(inter.sum()/uu)if uu else None,'commonOralDepthMAEMM':float(np.mean(abs(d[inter]-dd[inter]))*1000)if covered else None,'actualRenderedTargetMaskSHA':hasharr(t),'actualCandidateMaskSHA':hasharr(mm)};rr['arms'][arm]['held'].append(z);imgs.append(im);crops.append(crop(q[arm],im,CAMS[aa]));
                # Save true original and candidate renders as private, immutable actual geometry images only.
                if aa in (180,135,90):
                    key=f'{k}-{aa}';boards.append((key,crops));fullboards.append((key,imgs))
                for idx,name in enumerate(models):
                    fn=private/f'{k}-{aa}-{name}-clay.png';Image.fromarray(imgs[idx]).save(fn);files[fn.name]=sha(fn)
        rows.append(rr);print(k,w,'true pairs',len(gt),'outdomain',rr['actualTargetOutsideStudyActiveV'],{a:{'RMS':round(rr['arms'][a]['nativeError']['all']['RMSMM'],4),'newPairs':rr['arms'][a]['nativeNewStrictPairCount'],'seamGapMM':rr['arms'][a]['actualSkinOralSeamGapMM']}for a in AB},flush=True)

def board(z,title,dest,cellW,cellH):
    im=Image.new('RGB',(3*cellW+50,len(z)*(cellH+35)+80),'#e8edf0');d=ImageDraw.Draw(im);f=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',20);sf=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',15);d.text((12,12),title,font=f,fill='#1a3445')
    for j,txt in enumerate(['Actual original target preset','A global affine transfer','B local differential transfer']):d.text((15+j*cellW,47),txt,font=sf,fill='#17354a')
    for i,(name,img)in enumerate(z):
        y=78+i*(cellH+35);d.text((15,y),name,font=sf,fill='#17354a');
        for j,arr in enumerate(img):
            p=Image.fromarray(arr);p.thumbnail((cellW-14,cellH),Image.Resampling.LANCZOS);im.paste(p,(15+j*cellW+(cellW-14-p.width)//2,y+22))
    im.save(dest,quality=91)
board(boards,'Q4/e9  |  private actual native A/I/O source-target mouth comparison',private/'actual-mouth-clay-comparison.jpg',285,150);board(fullboards,'Q4/e9  |  private exact native original target versus transferred functions',private/'actual-full-face-comparison.jpg',285,245)
agg={}
for a in AB:
    rr=[r['arms'][a]for r in rows];end=[r['arms'][a]for r in rows if r['weight']==1.];held=[h for r in end for h in r['held']if h['qualifiedVisibleActualTargetOralPixels']];iou=[h['oralIoU']or 0 for h in held];de=[h['commonOralDepthMAEMM']for h in held if h['commonOralDepthMAEMM']is not None];r={'endpointMeanRMSMM':float(np.mean([x['nativeError']['all']['RMSMM']for x in end])),'endpointWorstRMSMM':max(x['nativeError']['all']['RMSMM']for x in end),'endpointWorstP95MM':max(x['nativeError']['all']['p95MM']for x in end),'meanEligibleHeldOralIoU':float(np.mean(iou))if iou else None,'meanCommonOralDepthMAEMM':float(np.mean(de))if de else None,'visibleEligibleHeldCount':len(held),'commonVisibleHeldCount':len(de),'missingVisibleSourceMaskCount':sum(h['candidateVisibleOralPixels']==0 for h in held),'newStrictPairOccurrences':sum(x['nativeNewStrictPairCount']for x in rr),'newDegenerateOccurrences':sum(x['nativeNewDegenerateCount']for x in rr),'maxSharedSkinOralGapMM':max(x['actualSkinOralSeamGapMM']for x in rr),'targetOutsideStudyMaxMM':max(x['actualTargetOutsideStudyMaxMM']for x in rows),'targetOutsideCandidatePExact':all(x['targetOutsideCandidatePExact']for x in rr)}
    r['gates']={'restTopologyNativeReadback':r['targetOutsideCandidatePExact']and fr['arms'][a]['nativeReadbackExact'],'supportRMSP95':r['endpointWorstRMSMM']<=1 and r['endpointWorstP95MM']<=2,'heldMask':bool(iou)and r['meanEligibleHeldOralIoU']>=.95 and r['missingVisibleSourceMaskCount']==0,'heldDepth':len(de)==len(held)>0 and r['meanCommonOralDepthMAEMM']<=1,'noNewPhysicalAndSeam':r['newStrictPairOccurrences']==0 and r['newDegenerateOccurrences']==0 and r['maxSharedSkinOralGapMM']<=.01,'trueTargetOutsideScope':r['targetOutsideStudyMaxMM']<=.01};agg[a]=r
A,BG=agg['A'],agg['B'];relative={'RMSGainOrNoninferiority':BG['endpointMeanRMSMM']<=(.8*A['endpointMeanRMSMM']if A['endpointMeanRMSMM']>.25 else A['endpointMeanRMSMM']+.10),'heldMaskNoninferior':BG['meanEligibleHeldOralIoU']>=A['meanEligibleHeldOralIoU']-.01,'heldDepthNoninferior':BG['meanCommonOralDepthMAEMM']<=A['meanCommonOralDepthMAEMM']+.10,'physicalNoninferior':BG['newStrictPairOccurrences']<=A['newStrictPairOccurrences']and BG['newDegenerateOccurrences']<=A['newDegenerateOccurrences'],'BAllAbsolute':all(BG['gates'].values())}
out={'protocolSHA':fr['protocolSHA'],'candidateFreezeSHA':sha(ROOT/'results/candidate-freeze.json'),'targetTruthLockSHA':sha(private/'target-motion-lock.json'),'camera':{str(i):c.describe()for i,c in CAMS.items()},'actualScope':{'fixedSourceDerivedSupportV':len(sup),'oneRingV':len(one),'selectedPhysicalT':int(selected.sum()),'contextPhysicalT':len(Ffull),'sampleCount':len(rows),'sourceBaseline':"actual original target's own native viseme pose, not a generated regression target"},'rows':rows,'aggregate':agg,'relativeGates':relative,'privateActualRenderFilesSHA':files,'privateActualBoardsSHA':{p.name:sha(p)for p in private.glob('*.jpg')},'evaluatorSeconds':time.perf_counter()-T0}
dump(ROOT/'results/evaluation.json',out);print(json.dumps({'aggregate':agg,'relative':relative,'sec':out['evaluatorSeconds']},indent=2),flush=True)
