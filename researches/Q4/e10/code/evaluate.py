"""Independent evaluator of previously frozen actual authored-ear candidates; no fit or tuning."""
from ear_model import *
from fit import load_cache,image
from base.qa.strict_crossing_gate import exact,cross_exact
from PIL import ImageDraw,ImageFont
from itertools import chain
def pairs(p,m):
 f=m['ear']['T'];area=np.linalg.norm(np.cross(p[f[:,1]]-p[f[:,0]],p[f[:,2]]-p[f[:,0]]),axis=1)
 return {'self':set(map(tuple,exact(p,f,np.ones(len(f),bool)).tolist())),'host':set(map(tuple,cross_exact(p,f,m['hostP'],m['hostF']).tolist())),'degenerate':set(np.flatnonzero(area<=1e-14).tolist())}
def native_metrics(m,p,q,v,u):
 E=np.linalg.norm((p-q)*1000,axis=1);g=[]
 for i,k in enumerate(NAMES):
  a=unity_to_fbx(m['neu'][k]+np.asarray(v).reshape(2,3)[i])
  b=unity_to_fbx(m['neu'][k]+np.asarray(u).reshape(2,3)[i])
  g.append(float(np.degrees(Rotation.from_matrix(a.T@b).magnitude())))
 return {'rmsMM':float(np.sqrt(np.mean(E**2))),'maxMM':float(E.max()),'p95MM':float(np.percentile(E,95)),'geodesicDeg':g,'maxGeodesicDeg':max(g),'perSourceAxisDeltaDeg':(np.asarray(v)-u).tolist()}
def hfile(fn):return sha(Path(fn).read_bytes())
def board(out,results,images,kind):
 f=lambda s:ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',s)
 names=list(results);N=235
 if kind=='train':
  ys=(0,90)
 else:ys=(-65,65)
 ww=6*(N+5)+16;hh=65+len(names)*(N+40);im=Image.new('RGB',(ww,hh),'#eef2f7');draw=ImageDraw.Draw(im)
 draw.text((10,9),'Actual original authored ear motion | A: 6 free Euler controls | B: 2 native Y controls',font=f(20),fill='#24384b')
 for j,y in enumerate(ys):
  for i,arm in enumerate(('source','A','B')):draw.text((8+(3*j+i)*(N+5),40),f'{y:+d}° {arm}'+(' held'if kind=='held'else' train'),font=f(15),fill='#24384b')
 for i,name in enumerate(names):
  r=results[name];k=r['actualAuthorClip'].removesuffix('.anim');yy=65+i*(N+40)
  draw.text((8,yy),f'{k} | A {r["A"]["native"]["rmsMM"]:.3f} mm / {r["A"]["native"]["maxGeodesicDeg"]:.2f}°    B {r["B"]["native"]["rmsMM"]:.3f} mm / {r["B"]["native"]["maxGeodesicDeg"]:.2f}°',font=f(15),fill='#24384b')
  for j,y in enumerate(ys):
   for ii,arm in enumerate(('source','A','B')):
    q=Image.fromarray(images[(name,arm,y)]).resize((N,N),Image.Resampling.LANCZOS);im.paste(q,(8+(3*j+ii)*(N+5),yy+22))
 im.save(out/f'actual-{kind}-comparison.jpg',quality=91)
if __name__=='__main__':
 public=D/'train';fd=D/'frozen';private=D/'private-eval';out=D/'evaluated';out.mkdir(exist_ok=False)
 lock=json.loads((public/'lock.json').read_text());fr=json.loads((fd/'freeze.json').read_text())
 assert hfile(public/'lock.json')==fr['sourceTrainingLockSHA'] and hfile(private/'truth.json')==lock['truthSHA']
 m=load_cache(public/'neutral-native-rig.npz');private_truth=json.loads((private/'truth.json').read_text())
 pn=pos(m,ZERO);cs={y:cache(m,y,HELD_N if y in HELD else TRAIN_N)for y in chain(TRAIN,HELD)}
 ns={y:render(m,pn,c)[0]for y,c in cs.items()}
 results={};images={};heldsha={};rawdir=out/'private-rendered';rawdir.mkdir()
 for name,case in fr['armCases'].items():
  tr=private_truth[name];v=np.asarray(tr['actualNativeOffsets']);p=np.load(private/f'{name}-ear-native-P.npy');assert np.array_equal(p,pos(m,v))
  basephys=pairs(p,m);native={};support=0
  for y,c in cs.items():
   a,vis=render(m,p,c);images[name,'source',y]=a
   if y in HELD:
    fn=rawdir/f'{name}-source-{y:+d}.png';Image.fromarray(a).save(fn)
    n=int(masks(a,ns[y])[1].sum());eligible=n>=100 and vis.sum()>=500;support+=eligible
    native[str(y)]={'actualSourceVisibleEarPixels':int(vis.sum()),'actualOrdinaryChangedPixels':n,'eligible':bool(eligible),'pngSHA':hfile(fn)}
   else:assert np.array_equal(a,image(public/f'{name}-{y:+d}.png'))
  by=ZERO.copy();by[YIDX]=v[YIDX]
  r={'actualAuthorClip':tr['actualAuthorClip'],'actualSourceSHA':tr['clipSHA'],'actualAuthorOffsets':v.tolist(),'sourceNativeMotionRMSMM':tr['actualEarRMSMotionMM'],'sourceOriginalPhysical':{k:len(x)for k,x in basephys.items()},'sourceOriginalPhysicalIDs':{k:sorted(x)for k,x in basephys.items()},'nativeHeldSupportViews':int(support),'nativeHeldSupport':native,'BOnTrueSourceYDiagnosticOnly':native_metrics(m,pos(m,by),p,by,v)}
  for arm in ('A','B'):
   a=case[arm];u=np.asarray(a['offsets']);fn=fd/f'{name}-{arm}-P.npy';assert a['candidatePSHA']==hfile(fn)
   q=np.load(fn);assert np.array_equal(q,pos(m,u));met=native_metrics(m,q,p,u,v);ph=pairs(q,m)
   phy={k:{'actual':len(x),'source':len(basephys[k]),'new':len(x-basephys[k]),'removed':len(basephys[k]-x),'newOriginalIDs':sorted(x-basephys[k])}for k,x in ph.items()}
   rows={}
   for y,c in cs.items():
    b,bv=render(m,q,c);images[name,arm,y]=b
    if y in HELD:
     fn=rawdir/f'{name}-{arm}-{y:+d}.png';Image.fromarray(b).save(fn);rows[str(y)]=quality(b,images[name,'source',y],ns[y]);rows[str(y)]['pngSHA']=hfile(fn)
   ml=float(np.mean([o['loss']for o in rows.values()]));mi=float(np.mean([o['visibleForegroundIoU']for o in rows.values()]));mc=float(np.mean([o['changedCueIoU']for o in rows.values()]))
   gates={'nativeOrientation':met['maxGeodesicDeg']<=2.5,'nativeRMS':met['rmsMM']<=2,'heldLoss':ml<=.035,'heldIoU':mi>=.99,'heldSupport':support>=3,'sourceRelativePhysical':all(o['new']==0 for o in phy.values())}
   r[arm]={'native':met,'held':rows,'meanHeldLoss':ml,'meanHeldIoU':mi,'meanChangedCueIoU':mc,'physical':phy,'gates':gates,'pass':all(gates.values()),'fit':a}
  results[name]=r; print(name,tr['actualAuthorClip'],[(k,r[k]['native']['rmsMM'],r[k]['native']['geodesicDeg'],r[k]['meanHeldLoss'],r[k]['pass'],{i:v['new']for i,v in r[k]['physical'].items()})for k in ('A','B')],flush=True)
 for kind in ('train','held'):board(out,results,images,kind)
 mean=lambda arm,fn:float(np.mean([fn(c[arm])for c in results.values()]))
 aggregate={}
 for arm in ('A','B'):
  aggregate[arm]={'casePass':sum(c[arm]['pass']for c in results.values()),'meanNativeRMSMM':mean(arm,lambda a:a['native']['rmsMM']),'meanMaxGeodesicDeg':mean(arm,lambda a:a['native']['maxGeodesicDeg']),'meanHeldLoss':mean(arm,lambda a:a['meanHeldLoss']),'meanHeldIoU':mean(arm,lambda a:a['meanHeldIoU']),'meanHeldChangedCueIoU':mean(arm,lambda a:a['meanChangedCueIoU']),'requested':sum(c[arm]['fit']['requested']for c in results.values()),'unique':sum(c[arm]['fit']['unique']for c in results.values()),'seconds':sum(c[arm]['fit']['elapsedSeconds']for c in results.values()),'newPhysicalOccurrences':{k:sum(c[arm]['physical'][k]['new']for c in results.values())for k in ('self','host','degenerate')}}
 A,B=aggregate['A'],aggregate['B'];relative={'passingCases':B['casePass']>=A['casePass'],'nativeRMS':B['meanNativeRMSMM']<=A['meanNativeRMSMM']+.5,'orientation':B['meanMaxGeodesicDeg']<=A['meanMaxGeodesicDeg']+1,'heldLoss':B['meanHeldLoss']<=A['meanHeldLoss']+.01}
 result={'actualSourceTrainLockSHA':fr['sourceTrainingLockSHA'],'actualCandidateFreezeSHA':hfile(fd/'freeze.json'),'actualProtocolSHA':fr['protocolSHA'],'actualHeldViews':list(HELD),'eligibleCases':len(results),'caseResults':results,'qualifiedAggregate':aggregate,'BNoninferiority':relative,'BNoninferior':all(relative.values()),'absoluteAllCase':{k:aggregate[k]['casePass']==len(results)for k in ('A','B')},'BTrueYRepresentationRMSMeanMM':float(np.mean([v['BOnTrueSourceYDiagnosticOnly']['rmsMM']for v in results.values()])),'actualBoards':{x:hfile(out/x)for x in ('actual-train-comparison.jpg','actual-held-comparison.jpg')},'scope':'Actual authored static direct relative local source transforms, normalized original positive weights; no native engine/captured motion/generalization. Geometry original P/I/UV/J/W and fixed host not edited; proposals are root rotation controls only. Self/cross strict not swept, ignores coplanar/point contact. Matched fixed renderer uses native texture RGB sampled unlit.'}
 write_json(out/'evaluation.json',result);print(json.dumps({k:result[k]for k in ('qualifiedAggregate','BNoninferiority','BNoninferior','absoluteAllCase','BTrueYRepresentationRMSMeanMM')},indent=2));print('evaluation SHA',hfile(out/'evaluation.json'))
