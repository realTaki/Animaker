"""Actual native authored bilateral VRC target evaluator after immutable A/B source-input predictions."""
from known import *
from alpha_model import Head,composite_fast
from base.qa.strict_crossing_gate import exact
from PIL import Image,ImageDraw,ImageFont
import time
def stats(P,Q,sel):
 e=np.linalg.norm(P-Q,axis=1)[sel]*1000
 return {'rows':len(e),'rmsMM':float(np.sqrt(np.mean(e**2))),'p95MM':float(np.percentile(e,95)),'maxMM':float(e.max())}if len(e)else {'rows':0,'rmsMM':None,'p95MM':None,'maxMM':None}
def physical(P,F,sel):
 z=P[F];area=np.linalg.norm(np.cross(z[:,1]-z[:,0],z[:,2]-z[:,0]),axis=1)
 return {'strict':set(map(tuple,exact(P,F,sel).tolist())),'degenerate':set(map(int,np.flatnonzero((area<=1e-14)&sel)))}
def mask_delta(a,n):return np.max(abs(a.astype(np.int16)-n.astype(np.int16)),axis=2)>4
def region(a,b,neu,c):
 x0,y0,x1,y1=c;rr=np.s_[y0:y1,x0:x1];ca=mask_delta(a,neu);cb=mask_delta(b,neu);x=ca[rr];y=cb[rr];u=x|y;n=int(u.sum())
 aa=a[rr];bb=b[rr]
 return {'sourceChangedCuePixels':int(x.sum()),'candidateChangedCuePixels':int(y.sum()),'localChangedCueIoU':float((x&y).sum()/n)if n else 1.,'localChangedUnionRGBL1':float(abs(aa.astype(np.int16)-bb.astype(np.int16))[u].sum()/(765*n))if n else 0.,'actualSourceCueOutsideLocalROI':int(ca.sum()-x.sum()),'actualCandidateCueOutsideLocalROI':int(cb.sum()-y.sum()),'wholeOrdinaryRGBL1':float(abs(a.astype(np.int16)-b.astype(np.int16)).mean()/255)}
def board(out,rows,images,kind):
 n=280;heads=(0,35);h=150 if kind=='eye-region'else n;im=Image.new('RGB',(6*(n+8)+16,69+len(rows)*(h+56)),'#eef2f7');d=ImageDraw.Draw(im);font=lambda x:ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',x)
 d.text((9,8),'Actual native VRC bilateral shape vs original unilateral source contract — '+kind,font=font(21),fill='#263849')
 for j,y in enumerate(heads):
  for k,a in enumerate(('source','A','B')):d.text((9+(3*j+k)*(n+8),42),f'{y:+d}° {a} actual held',font=font(16),fill='#263849')
 for i,(key,p)in enumerate(rows.items()):
  yy=69+i*(h+56);d.text((9,yy),f"{key} | A/B native active RMS {p['A']['nativeActiveUnion']['rmsMM']:.3f}/{p['B']['nativeActiveUnion']['rmsMM']:.3f} mm | pass {p['A']['pass']}/{p['B']['pass']}",font=font(16),fill='#263849')
  for j,y in enumerate(heads):
   for k,a in enumerate(('source','A','B')):
    x=images[key,y,a];dest=(9+(3*j+k)*(n+8),yy+25)
    if kind=='eye-region':
     x0,y0,x1,y1=p['fixedEyeROIByHeldYaw'][str(y)];a0=Image.fromarray(x[y0:y1,x0:x1]);a0.thumbnail((n,h),Image.Resampling.LANCZOS);im.paste(a0,(dest[0],dest[1]+(h-a0.height)//2))
    else:im.paste(Image.fromarray(x).resize((n,n),Image.Resampling.LANCZOS),dest)
 fn=out/f'actual-held-{kind}.jpg';im.save(fn,quality=92);return hfile(fn)
if __name__=='__main__':
 t=time.monotonic();fd=D/'frozen';fr=json.loads((fd/'freeze.json').read_text());assert hfile(D/'protocol.md')==fr['protocolSHA']
 raw,tx=raw_source();assert sha(raw)==fr['actualOriginalSourceFBXSHA']and sha(tx)==fr['actualSourceTextureSHA']
 g=load_known(raw);assert digest(g)==fr['actualNeutralSourceAttributes']
 # Actual selected original VRC bilateral target now accessed after candidate freeze.
 h=Head();original=h.g
 for k,b in (('P','P'),('T','T'),('UV','TU'),('N','TN'),('TM','TM')):assert np.array_equal(g[k],original[b]),k
 assert len(g['skin'])==len(original['skin'])and all(a[0]==b[0]and np.array_equal(a[1],b[1])and np.array_equal(a[2],b[2])for a,b in zip(g['skin'],original['skin']))
 assert np.array_equal(h.center,g['center'])and h.span==g['span']
 for k,v in g['known'].items():assert np.array_equal(v,original['shapes'][k])
 out=D/'evaluated';out.mkdir(exist_ok=False);dest=out/'private-rgb';dest.mkdir()
 P=g['P'];F=g['T'];rows={};images={};neu={}
 for y in HELD:
  neu[y]=composite_fast(h.fragments(P,y,N));Image.fromarray(neu[y]).save(dest/f'neutral-{y:+d}.png')
 allv=np.ones(len(P),bool);fixedopt=np.zeros(len(P),bool);fixedopt[g['optV']]=True
 for state,rec in fr['casePredictions'].items():
  target=MAP[state]['target'];dal=original['shapes'][target];assert np.isfinite(dal).all()
  truth=P+dal;native_max=float(np.linalg.norm(dal,axis=1).max()*1000);source_active=np.linalg.norm(dal,axis=1)>1e-7
  known_active=freeze_input_active(g,state);act=source_active|known_active;optact=act&fixedopt
  chosen=act[F].any(1);chosen[g['optT']]=True
  srcviews={};refs={};qualviews=[]
  for y in HELD:
   f=h.fragments(truth,y,N);a=composite_fast(f);refs[y]=a;images[state,y,'source']=a
   fn=dest/f'{state}-{y:+d}-source.png';Image.fromarray(a).save(fn);rview=region(a,a,neu[y],rec['fixedLocalROIByActualHeldYaw'][str(y)])
   rview['actualSourceRGBSHA']=hfile(fn);rview['actualSourceAlphaLayerStats']=f['stats'];srcviews[str(y)]=rview
   if rview['sourceChangedCuePixels']>=100:qualviews.append(y)
  source_ok=bool(native_max>=.2 and len(qualviews)>=3)
  physcache={}
  def getphys(x):
   z=ah(x)
   if z not in physcache:physcache[z]=physical(x,F,chosen)
   return physcache[z]
  ps=getphys(truth)
  irises={}
  for j in (12,13):
   ix=np.asarray(h.cc[j]['rawVIndices']);irises[str(j)]={'sourceNativeCentroidShiftMM':((truth[ix]-P[ix]).mean(0)*1000).tolist(),'sourceNativeMeanMotionMM':float(np.linalg.norm(truth[ix]-P[ix],axis=1).mean()*1000)}
  r={'actualOriginalBilateralVRCKey':target,'actualSourceTargetDeltaSHA':ah(dal),'actualNativeSourceMaxMotionMM':native_max,'actualSourceTargetActiveV':int(source_active.sum()),'knownInputActiveV':int(known_active.sum()),'actualNativeActiveUnionV':int(act.sum()),'actualTargetOnlyActiveV':int((source_active&~known_active).sum()),'actualOpticActiveUnionV':int(optact.sum()),'actualStrictChosenOriginalT':int(chosen.sum()),'sourceActualEligibleViewYaws':qualviews,'actualSourceEndpointQualified':source_ok,'actualSourceHeldRGB':srcviews,'actualSourceIrisComponents':irises,'actualSourceInheritedPhysical':{k:len(v)for k,v in ps.items()},'actualSourceOriginalPhysicalIDs':{k:sorted(v)for k,v in ps.items()},'fixedEyeROIByHeldYaw':rec['fixedLocalROIByActualHeldYaw']}
  for a in ('A','B'):
   fn=fd/f'{state}-{a}-P.npy';assert hfile(fn)==rec[a]['candidateNativePSHA'];Q=np.load(fn);assert ah(Q)==rec[a]['PArraySHA']
   ks=MAP[state][a];x,z=(g['known'][k]for k in ks);assert np.array_equal(Q,P+x+z)
   exact_support=np.any(x!=0,axis=1)|np.any(z!=0,axis=1);outside=bool(np.array_equal(Q[~exact_support],P[~exact_support]))
   ph=getphys(Q);phrows={k:{'source':len(ps[k]),'actual':len(v),'new':len(v-ps[k]),'missing':len(ps[k]-v),'newNativeIDs':sorted(v-ps[k])}for k,v in ph.items()}
   held={}
   for y in HELD:
    cand=composite_fast(h.fragments(Q,y,N));images[state,y,a]=cand;fn=dest/f'{state}-{y:+d}-{a}.png';Image.fromarray(cand).save(fn)
    row=region(refs[y],cand,neu[y],rec['fixedLocalROIByActualHeldYaw'][str(y)]);row['actualCandidateRGBSHA']=hfile(fn);held[str(y)]=row
   qrows=[held[str(y)]for y in qualviews];mi=float(np.mean([x['localChangedCueIoU']for x in qrows]))if qrows else None;ml=float(np.mean([x['localChangedUnionRGBL1']for x in qrows]))if qrows else None
   native=stats(Q,truth,act);opt=stats(Q,truth,optact);whole=stats(Q,truth,allv)
   irisR={}
   for j in (12,13):
    ix=np.asarray(h.cc[j]['rawVIndices']);s=np.zeros(len(P),bool);s[ix]=True;irisR[str(j)]={'actualCandidateCentroidShiftMM':((Q[ix]-P[ix]).mean(0)*1000).tolist(),'trueNativeIrisErrorMM':stats(Q,truth,s)}
   gates={'actualSourceEndpointQualified':source_ok,'exactOriginalSourceAndOutsideKnownNonzeroSupport':outside,'activeUnionRMS':bool(native['rmsMM'] is not None and native['rmsMM']<=.30),'activeUnionP95':bool(native['p95MM'] is not None and native['p95MM']<=.75),'fixedOpticActiveRMS':bool(opt['rmsMM'] is not None and opt['rmsMM']<=.30),'heldLocalCueIoU':bool(mi is not None and mi>=.9),'heldLocalCueRGB':bool(ml is not None and ml<=.03),'sourceRelativeNoNewPhysical':all(v['new']==0 for v in phrows.values())}
   r[a]={'nativeActiveUnion':native,'fixedOpticActiveUnion':opt,'nativeWholeBody':whole,'actualIrisNativeComponentDiagnostics':irisR,'held':held,'meanQualifiedLocalCueIoU':mi,'meanQualifiedLocalUnionRGBL1':ml,'physical':phrows,'gates':gates,'pass':all(gates.values())}
  if state=='blink':assert rec['A']['PArraySHA']==rec['B']['PArraySHA']and all(r['A']['held'][str(y)]['actualCandidateRGBSHA']==r['B']['held'][str(y)]['actualCandidateRGBSHA']for y in HELD)
  rows[state]=r;print(state,'source active/extra',r['actualSourceTargetActiveV'],r['actualTargetOnlyActiveV'],'qual',qualviews,'source contacts',r['actualSourceInheritedPhysical'],[(a,r[a]['nativeActiveUnion']['rmsMM'],r[a]['fixedOpticActiveUnion']['rmsMM'],r[a]['meanQualifiedLocalCueIoU'],r[a]['meanQualifiedLocalUnionRGBL1'],{k:v['new']for k,v in r[a]['physical'].items()},r[a]['pass'])for a in ('A','B')],flush=True)
 def aggregate(states,arm):
  v=[rows[s][arm]for s in states]
  def avg(fn):
   q=[fn(x)for x in v];return float(np.mean(q))if all(z is not None for z in q)else None
  return {'absolutePass':sum(x['pass']for x in v),'meanNativeActiveUnionRMSMM':avg(lambda x:x['nativeActiveUnion']['rmsMM']),'meanNativeOpticActiveRMSMM':avg(lambda x:x['fixedOpticActiveUnion']['rmsMM']),'meanLocalCueIoU':avg(lambda x:x['meanQualifiedLocalCueIoU']),'meanLocalUnionRGBL1':avg(lambda x:x['meanQualifiedLocalUnionRGBL1']),'novelPhysicalOccurrences':{k:sum(x['physical'][k]['new']for x in v)for k in ('strict','degenerate')}}
 gaze={a:aggregate(('up','down'),a)for a in ('A','B')};all_={a:aggregate(tuple(MAP),a)for a in ('A','B')}
 rel={}
 for a,b in (('A','B'),('B','A')):
  x,y=gaze[a],gaze[b];g=1-x['meanNativeActiveUnionRMSMM']/y['meanNativeActiveUnionRMSMM']if y['meanNativeActiveUnionRMSMM']>1e-12 else 0
  q={'relativeMeanNativeRMSGain20Percent':g>=.2,'noGazeCaseRMSHarm10HundredthMM':all(rows[s][a]['nativeActiveUnion']['rmsMM']<=rows[s][b]['nativeActiveUnion']['rmsMM']+.10 for s in ('up','down')),'heldGazeCueIoUNoninferiority':bool(x['meanLocalCueIoU']is not None and y['meanLocalCueIoU']is not None and x['meanLocalCueIoU']>=y['meanLocalCueIoU']-.02),'absoluteGazePassCountNoninferior':x['absolutePass']>=y['absolutePass'],'novelGazePairOccurrencesNonincreasing':sum(x['novelPhysicalOccurrences'].values())<=sum(y['novelPhysicalOccurrences'].values())}
  rel[f'{a}_vs_{b}']={'meanNativeRMSGain':g,'gates':q,'pass':all(q.values())}
 boardsha={kind:board(out,rows,images,kind)for kind in ('full','eye-region')}
 r={'originalSourceFBXSHA':sha(raw),'sourceOriginalArchiveSHA':hfile(Z),'actualOriginalSourceAndKnownInputIndependentDecoderExact':True,'actualOriginalCandidateFreezeSHA':hfile(fd/'freeze.json'),'protocolSHA':fr['protocolSHA'],'actualHeldYaws':list(HELD),'cases':rows,'aggregateAll':all_,'aggregateGazeOnly':gaze,'symmetricRelativeOverGazeOnly':rel,'actualBlinkCandidateNativePAndHeldRGBExactlyIdentical':True,'actualOriginalSourceBoardsSHA':boardsha,'actualEvaluationElapsedS':time.monotonic()-t,'scope':'Actual independent original source author VRC morph endpoint compared to actual source authored unilateral standard/custom morph-only fields at equal +1 each. No platform/eye-bone/runtime/Unity claim or source edit. Native strict source-relative actual original static body only.'}
 wr(out/'evaluation.json',r);print('evaluationSHA',hfile(out/'evaluation.json'));print(json.dumps({'all':all_,'gaze':gaze,'relative':rel},indent=2))
