"""Frozen Q mobile wardrobe actual source evaluation only. Actual private true labels opened after both states frozen."""
from wardrobe import *
from base.qa.strict_crossing_gate import exact,cross_exact
from PIL import ImageDraw,ImageFont
import time
def rms(p,q,active):
 e=np.linalg.norm((p-q)[active],axis=1)*1000
 return float(np.sqrt(np.mean(e**2))) if len(e)else None
def geom(p,q,active):
 e=np.linalg.norm(p-q,axis=1)*1000
 return {'allClothesRMSMM':float(np.sqrt(np.mean(e**2))),'activeUnionRMSMM':rms(p,q,active),'maxMM':float(e.max()),'unchangedExactOutsideDictionarySupport':bool(np.array_equal(p[~active],q[~active]))}
def physical(m,p):
 f=m['clothesF'];b=m['bodyF'];z=p[f];area=np.linalg.norm(np.cross(z[:,1]-z[:,0],z[:,2]-z[:,0]),axis=1)
 return {'self':set(map(tuple,exact(p,f,np.ones(len(f),bool)).tolist())),'body':set(map(tuple,cross_exact(p,f,m['bodyP'],b).tolist())),'degenerate':set(map(int,np.flatnonzero(area<=1e-14)))}
def held_metrics(a,b):
 l=loss(a,b);return {**l,'ordinaryForegroundIoU':iou(a,b),'ordinaryRGBL1PerTrueForeground':float(l['ordinaryRGBL1PixelEq']/max(int(mask(b).sum()),1))}
def compose(out,rows,images,views,kind):
 n=265;im=Image.new('RGB',(6*(n+4)+16,70+len(rows)*(n+34)),'#edf1f6');d=ImageDraw.Draw(im);font=lambda x:ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',x)
 d.text((9,8),'Actual original Q Mobile authored wardrobe OFF states | A silhouette, B silhouette + ordinary RGB',font=font(22),fill='#243c4f')
 for i,y in enumerate(views):
  for j,k in enumerate(('source','A','B')):d.text((9+(3*i+j)*(n+4),45),f'{y:+d}° {k} {kind}',font=font(15),fill='#243c4f')
 for i,(k,v)in enumerate(rows.items()):
  yy=69+i*(n+34);d.text((9,yy),f"{v['actualSourceClip']} | exact A/B {v['A']['pass']}/{v['B']['pass']} | practical near states {v['A']['nearCount']}→{v['B']['nearCount']}",font=font(15),fill='#243c4f')
  for j,y in enumerate(views):
   for ii,arm in enumerate(('source','A','B')):
    dest=(9+(3*j+ii)*(n+4),yy+23)
    a=images.get((k,arm,y))
    if a is None:d.text((dest[0]+12,dest[1]+40),'ABSTAIN (no unique)',font=font(16),fill='#243c4f')
    else:im.paste(Image.fromarray(a).resize((n,n),Image.Resampling.LANCZOS),dest)
 fn=out/f'actual-{kind}-comparison.jpg';im.save(fn,quality=91);return hfile(fn)
if __name__=='__main__':
 src=D/'observations';private=D/'truth-private';fd=D/'frozen';lock=json.loads((src/'lock.json').read_text());fr=json.loads((fd/'freeze.json').read_text())
 assert hfile(src/'lock.json')==fr['actualObservationLockSHA'] and hfile(private/'actual-author-truth.json')==lock['sourcePrivateTruthSHA']
 m=read_cache(src/'native-dictionary-private.npz');truth=json.loads((private/'actual-author-truth.json').read_text());out=D/'evaluated';out.mkdir(exist_ok=False);rasterout=out/'native-rgb-private';rasterout.mkdir()
 active=np.any(np.linalg.norm(m['ds'],axis=2)>1e-9,axis=0)
 rows={};images={};phcache={};t=time.monotonic()
 def phys(p):
  key=sha(p.tobytes())
  if key not in phcache:phcache[key]=physical(m,p)
  return phcache[key]
 for name,case in fr['cases'].items():
  tr=truth[name];source=np.load(private/f'{name}-actual-clothes-P.npy');state=tr['nativeAuthorState'];assert np.array_equal(source,points(m,state));basephys=phys(source)
  actual_source_support=np.linalg.norm(m['ds'][state.index(1)],axis=1)>1e-9;sup=actual_source_support[m['clothesF']].any(1)
  fullsup=np.r_[np.zeros(len(m['bodyF']),bool),sup];visids=set();sources={};srcrows={}
  for y in (*TRAIN,*HELD):
   n=NTRAIN if y in TRAIN else NHELD;a,h=render(m,source,y,n);images[name,'source',y]=a;sources[y]=a
   if y in TRAIN:
    fn=src/f'{name}-{y}.png';assert np.array_equal(a,read_rgb(fn))
    fi=np.unique(h[h>=len(m['bodyF'])]-len(m['bodyF']));visids.update(map(int,np.unique(m['clothesF'][fi])))
   else:
    fn=rasterout/f'{name}-source-{y:+d}.png';Image.fromarray(a).save(fn)
   visible=int(((h>=0)&fullsup[np.maximum(h,0)]).sum());srcrows[str(y)]={'actualSourceSupportVisiblePixels':visible,'rgbSHA':hfile(fn)}
  hidden=active.copy();hidden[list(visids)]=False
  r={'actualSourceClip':tr['actualClipName'],'sourceClipSHA':tr['clipSHA'],'actualSourceNativeState':state,'actualSourceNativeAuthoredCurveValue':tr['actualAuthorCurveValue'],'actualNativeSupportVertices':tr['activeNativeClothesVertices'],'actualNativeSupportTriangles':tr['actualSupportAnyCornerTriangles'],'actualNativeMaxMotionMM':tr['actualNativeMaxMotionMM'],'actualSourceNativeStrict':{k:len(v)for k,v in basephys.items()},'actualSourceNativeStrictIDs':{k:sorted(v)for k,v in basephys.items()},'actualSourceViews':srcrows,'nativeActiveUnionCount':int(active.sum()),'activeNotWinnerFaceObservedInTrainCount':int(hidden.sum()),'actualTrainSource':lock['actualObservations'][name],'candidateBank':case['candidateBank'],'silhouetteOnePixelBudget':case['silhouetteOnePixelBudget'],'ordinaryCueOnePixelBudget':case['ordinaryCueOnePixelBudget']}
  for arm in ('A','B'):
   aa=case[arm];sel=aa['selected'];near=[]
   for s in aa['practicalNearSet']:
    p=points(m,s);near.append({'state':s,'nativeActiveUnionRMSMM':rms(p,source,active),'sourceActiveNotWinnerFaceObservedRMSMM':rms(p,source,hidden)})
   o={'selected':sel,'exactMinSet':aa['exactMinSet'],'exactCount':aa['exactAmbiguityCount'],'nearCount':aa['practicalAmbiguityCount'],'nearSet':near,'trueSourceInNearSet':state in aa['practicalNearSet'],'worstNearNativeActiveRMSMM':max((z['nativeActiveUnionRMSMM']for z in near),default=None),'worstNearNotWinnerFaceObservedRMSMM':max((z['sourceActiveNotWinnerFaceObservedRMSMM']for z in near if z['sourceActiveNotWinnerFaceObservedRMSMM']is not None),default=None),'runnerUpMargin':aa['runnerUpMargin'],'requested':aa['requests']}
   if sel is None:
    o.update({'pass':False,'correctState':False,'abstained':True});r[arm]=o;continue
   p=np.load(fd/f'{name}-{arm}-P.npy');assert hfile(fd/f'{name}-{arm}-P.npy')==aa['frozenCandidatePSHA']and np.array_equal(p,points(m,sel))
   e=geom(p,source,active);ph=phys(p);physrows={k:{'source':len(basephys[k]),'selected':len(v),'new':len(v-basephys[k]),'newNativeFaceIDs':sorted(v-basephys[k])}for k,v in ph.items()}
   metrics={}
   for y in (*TRAIN,*HELD):
    n=NTRAIN if y in TRAIN else NHELD;a,h=render(m,p,y,n);images[name,arm,y]=a
    if y in HELD:
     fn=rasterout/f'{name}-{arm}-{y:+d}.png';Image.fromarray(a).save(fn);metrics[str(y)]={**held_metrics(a,sources[y]),'rgbSHA':hfile(fn)}
   hm=float(np.mean([z['ordinaryRGBL1PerTrueForeground']for z in metrics.values()]));hi=float(np.mean([z['ordinaryForegroundIoU']for z in metrics.values()]))
   gates={'correct':bool(sel==state),'nativeActiveRMS':bool(e['activeUnionRMSMM']<=.1),'exactOutsideSupport':e['unchangedExactOutsideDictionarySupport'],'heldRGB':bool(hm<=.01),'heldIoU':bool(hi>=.99),'sourceRelativePhysical':all(v['new']==0 for v in physrows.values())}
   o.update({'correctState':bool(sel==state),'abstained':False,'nativeGeometry':e,'physical':physrows,'held':metrics,'meanHeldRGBLoss':hm,'meanHeldIoU':hi,'gates':gates,'pass':all(gates.values()),'frozenCandidatePSHA':aa['frozenCandidatePSHA']});r[arm]=o
  rows[name]=r;print(name,r['actualSourceClip'],[(a,r[a]['pass'],r[a]['nearCount'],r[a]['worstNearNativeActiveRMSMM'],r[a]['runnerUpMargin'])for a in ('A','B')],flush=True)
 agg={}
 for a in ('A','B'):
  p=[r[a]for r in rows.values()]
  agg[a]={'correct':sum(z['correctState']for z in p),'absolutePass':sum(z['pass']for z in p),'exactCountMean':float(np.mean([z['exactCount']for z in p])),'nearCountMean':float(np.mean([z['nearCount']for z in p])),'meanWorstNearNativeActiveRMSMM':float(np.mean([z['worstNearNativeActiveRMSMM']for z in p])),'meanWorstNearNotWinnerFaceObservedRMSMM':float(np.mean([z['worstNearNotWinnerFaceObservedRMSMM']for z in p])),'meanRunnerUpMargin':float(np.mean([z['runnerUpMargin']for z in p])),'requests':sum(z['requested']for z in p),'oldPhysicalOccur':{k:sum(r['actualSourceNativeStrict'][k]for r in rows.values())for k in ('self','body','degenerate')},'newPhysicalOccur':{k:sum(z['physical'][k]['new']for z in p if 'physical'in z)for k in ('self','body','degenerate')}}
  select=[z for z in p if not z['abstained']];agg[a]['meanHeldRGBLoss']=float(np.mean([z['meanHeldRGBLoss']for z in select]))if select else None;agg[a]['meanHeldIoU']=float(np.mean([z['meanHeldIoU']for z in select]))if select else None
 A,B=agg['A'],agg['B'];count_reductions=[1-r['B']['nearCount']/r['A']['nearCount']for r in rows.values()];worst_gain=1-B['meanWorstNearNativeActiveRMSMM']/A['meanWorstNearNativeActiveRMSMM']if A['meanWorstNearNativeActiveRMSMM']>1e-12 else 0
 gates={'exactNoninferiority':B['correct']>=A['correct'] and B['absolutePass']>=A['absolutePass'],'noCaseHarm':all(not r['A']['pass']or r['B']['pass']for r in rows.values()),'nearCountGain25PercentAtLeastTwo':sum(z>=.25 for z in count_reductions)>=2,'meanWorstNativeActiveGain25Percent':worst_gain>=.25,'trueStateRetained':all(r['B']['trueSourceInNearSet']for r in rows.values())}
 bd={'actualTrain':compose(out,rows,images,TRAIN,'train'),'actualHeld':compose(out,rows,images,(0,65),'held')}
 result={'protocolSHA':fr['protocolSHA'],'actualObservationLockSHA':fr['actualObservationLockSHA'],'actualFrozenCandidateSHA':hfile(fd/'freeze.json'),'caseResults':rows,'aggregate':agg,'practicalNearCountReduction':count_reductions,'meanWorstNativeActiveRMSReduction':worst_gain,'relativeAndIncrementalGates':gates,'incrementalPracticalPass':all(gates.values()),'actualHeldViews':list(HELD),'actualBoardSHA':bd,'actualEvaluationElapsedSeconds':time.monotonic()-t,'sourceOriginalBodyUnchangedExact':True,'nativeSourcePhysicalScope':'Whole merged clothes self and clothes/body strict exact IDs in actual static native geometry; hidden stowed geometry remains, native body self not scored (exact unchanged), no tangent/coplanar/swept/dynamic or Unity runtime. Known dictionary and calibrated render, one source identity.'}
 wr(out/'evaluation.json',result);print(json.dumps({'aggregate':agg,'nearReductions':count_reductions,'worstGain':worst_gain,'gates':gates},indent=2));print('result SHA',hfile(out/'evaluation.json'))
