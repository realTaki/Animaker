"""After immutable A/B freeze, read exact author native endpoints and render held views and physical identities."""
from oral_model import *
from base.qa.strict_crossing_gate import exact,cross_exact
from scipy.ndimage import distance_transform_edt
from PIL import ImageDraw,ImageFont
import time
fr=json.loads((D/'results/candidate-freeze.json').read_text());ob=json.loads((D/'observations/observation-lock.json').read_text());assert fr['actualProtocolSHA']==sha(D/'protocol.md') and fr['sourceObservationLockSHA']==sha(D/'observations/observation-lock.json') and fr['fitSourceSHA']==sha(D/'fit.py')
truth=json.loads((D/'truth-private/actual-native-endpoint-targets.json').read_text());assert sha(D/'truth-private/actual-native-endpoint-targets.json')==ob['privateTargetLockSHA'];m=Oral();sel=np.unique(m.F);sourceSkin=m.allF[m.m.componentTI[0]];teethF=m.allF[m.m.componentTI[31]];tongueF=m.allF[m.m.componentTI[5]]
def pairs(P,F):return set(map(tuple,exact(P.astype(float),F,np.ones(len(F),bool))))
def physical(P,full=True):
 a={'selected':pairs(P,m.F),'skin':pairs(P,sourceSkin),'oral_teeth':set(map(tuple,cross_exact(P,sourceSkin,P,teethF))),'oral_tongue':set(map(tuple,cross_exact(P,sourceSkin,P,tongueF)))}
 if full:a['full']=pairs(P,m.allF)
 q=P[m.F];a['selectedDegenerate']=int((np.linalg.norm(np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]),axis=1)/2<=1e-12).sum());return a
def psum(a,t=None,n=None):
 return {k:({'count':len(v),'newVsExactAuthor':None if t is None else len(v-t[k]),'removedVsExactAuthor':None if t is None else len(t[k]-v),'newVsNeutral':None if n is None else len(v-n[k])}if isinstance(v,set)else v)for k,v in a.items()}
def stat(p,t,i):
 z=np.linalg.norm(p[i]-t[i],axis=1)*1000
 return {'V':len(z),'meanMM':float(z.mean()),'rmsMM':float(np.sqrt((z*z).mean())),'p95MM':float(np.percentile(z,95)),'maxMM':float(z.max())}
def iou(a,b):
 u=(a|b).sum();return None if not u else float((a&b).sum()/u)
def contour(a,b):
 ea=a&~cv2.erode(a.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool);eb=b&~cv2.erode(b.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
 if not ea.any()or not eb.any():return None
 return float((distance_transform_edt(~ea)[eb].mean()+distance_transform_edt(~eb)[ea].mean())/2)
def center(a):
 yy,xx=np.nonzero(a);return None if len(yy)==0 else np.array([xx.mean(),yy.mean()])
base=physical(m.P);rs=[];vrows=[];photos={}
for q in fr['cases']:
 c=q['case'];tr=truth[c];w0=np.zeros(len(m.k));w0[m.k.index(tr['key'])]=1
 T=np.load(D/f'truth-private/{c}-author-nativeP.npy');assert sha(D/f'truth-private/{c}-author-nativeP.npy')==tr['nativeTargetPSHA'] and np.array_equal(T,m.points(w0));active=np.flatnonzero(np.linalg.norm(T-m.P,axis=1)>1e-8)
 tp=physical(T);Tmid=m.P+.5*(T-m.P);hp=physical(Tmid,False)
 P={'Target':T};co={'Target':w0};ps={};ms={}
 for arm in q['arms']:
  name=arm['arm']
  if arm['status']!='fit':continue
  w=np.array(arm['coefficients']);p=np.load(D/f'results/candidates-private/{c}-{name}-P.npy');assert sha(D/f'results/candidates-private/{c}-{name}-P.npy')==arm['exactCandidatePSHA'] and np.array_equal(p,m.points(w))
  P[name]=p;co[name]=w;ps[name]=physical(p);ms[name]=physical(m.P+.5*(p-m.P),False)
 print(c,'true author',tr['key'],'common initial',q['commonInitialMode'],q['commonInitialStrength'],'actual source selected pairs',len(tp['selected']),'mid',len(hp['selected']),flush=True)
 for y in TRAIN+HELD:
  a={k:m.render(p,y,extra=True)for k,p in P.items()};t=a['Target'];rr={}
  for k,z in a.items():
   photos[c,y,k]=z['rgb'];photos[c,y,k+' clay']=z['clay'];ww=z['clay'].copy();ww[z['wire']]=[58,76,98];photos[c,y,k+' wire']=ww
   if k=='Target':continue
   am=t['masks'];bm=z['masks'];common=am['outer']&bm['outer'];cm=am['visible_mouth_union']&bm['visible_mouth_union'];u=center(am['visible_mouth_union']);v=center(bm['visible_mouth_union'])
   rr[k]={'outerIoU':iou(am['outer'],bm['outer']),'outerContourPx':contour(am['outer'],bm['outer']),'commonOuterVisibleDepthMAEMM':float(np.mean(abs(t['depth'][common]-z['depth'][common]))*1000),'commonMouthVisiblePixels':int(cm.sum()),'commonMouthVisibleDepthMAEMM':None if not cm.any()else float(np.mean(abs(t['depth'][cm]-z['depth'][cm]))*1000),'mouthUnionCentroidPxError':None if u is None or v is None else float(np.linalg.norm(u-v)),'mouthUnionContourPx':contour(am['visible_mouth_union'],bm['visible_mouth_union']),'features':{n:{'actualSourceVisiblePixels':int(am[n].sum()),'candidateVisiblePixels':int(bm[n].sum()),'maskIoU':iou(am[n],bm[n])}for n in ['mouth_dark','visible_mouth_union','visible_teeth','visible_tongue']}}
  vrows.append({'case':c,'yaw':y,'role':'train'if y in TRAIN else'held','fixedCamera':m.camera(y).describe(),'actualModels':rr})
 row={'case':c,'actualAuthorNativeEndpoint':tr,'commonDictionaryModeCorrect':q['commonInitialMode']==tr['key'],'actualTrueMovedNativeV':len(active),'actualNativeTargetPhysical':psum(tp,None,base),'actualNativeAuthorHalfInterpolationPhysical':psum(hp),'models':{}}
 for k,p in P.items():
  if k=='Target':continue
  w=co[k];a=[z['actualModels'][k]for z in vrows if z['case']==c and z['yaw']in HELD];eye=np.max(np.linalg.norm(p[m.eye]-m.P[m.eye],axis=1));tong=np.max(np.linalg.norm(p[m.tongue]-m.P[m.tongue],axis=1));nonmouth=np.max(np.linalg.norm(p[m.outer]-m.P[m.outer],axis=1))*1000
  feat={}
  for key in ['mouth_dark','visible_mouth_union','visible_teeth','visible_tongue']:
   u=[b['features'][key]['maskIoU']for b in a if b['features'][key]['maskIoU']is not None];qual=[b['features'][key]['maskIoU']for b in a if b['features'][key]['actualSourceVisiblePixels']>0]
   feat[key]={'meanIoUObservedUnionNonempty':None if not u else float(np.mean(u)),'meanIoUWhenActualSourceVisible':None if not qual else float(np.mean(qual)),'actualVisibleSourceViews':len(qual),'actualNonemptyUnionViews':len(u)}
  dep=[b['commonMouthVisibleDepthMAEMM']for b in a if b['commonMouthVisibleDepthMAEMM']is not None]
  row['models'][k]={'estimatedCoefficients':w.tolist(),'allCoefficientMAE':float(np.mean(abs(w-w0))),'activeTrueKeyError':float(abs(w[m.k.index(tr['key'])]-1)),'falseActiveKeysAbove0_01':int(((w>.01)&(w0==0)).sum()),'selectedNativeVertexError':stat(p,T,sel),'fullNativeVertexError':stat(p,T,np.arange(len(T))),'actualTargetMovedNativeVertexError':stat(p,T,active),'actualNativeTeethVertexError':stat(p,T,m.teeth),'actualTongueExactNeutral':bool(np.array_equal(p[m.tongue],m.P[m.tongue])),'actualEyeExactNeutral':bool(np.array_equal(p[m.eye],m.P[m.eye])),'nonMouthSkinMaxChangeMM':float(nonmouth),'heldMeanOuterIoU':float(np.mean([b['outerIoU']for b in a])),'heldMeanOuterContourPx':float(np.mean([b['outerContourPx']for b in a])),'heldMeanCommonOuterDepthMAEMM':float(np.mean([b['commonOuterVisibleDepthMAEMM']for b in a])),'heldMeanCommonMouthDepthMAEMM':None if not dep else float(np.mean(dep)),'heldMeanMouthPositionErrorPx':float(np.mean([b['mouthUnionCentroidPxError']for b in a if b['mouthUnionCentroidPxError']is not None])),'heldFeatureMetrics':feat,'endpointPhysical':psum(ps[k],tp,base),'halfInterpolationPhysical':psum(ms[k],hp)}
 rs.append(row)
# True actual ordinary atlas and clay/wire rendering boards, same exact cameras and source actual mouth states.
W,H=230,230;seq=[0,90,-30,30,-60,60,-90];font=lambda n:ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',n);B=Image.new('RGB',(7*W,90+9*(H+26)),'#eef1f4');d=ImageDraw.Draw(B);d.text((10,8),'Original Akane author VRC visemes · actual native dictionary and inverse estimation',font=font(27),fill='#20374e');d.text((10,43),'Identical actual training-pixel bank and start; A unrestricted mix, B one viseme + strength. Original source atlas, actual geometry; five new held views.',font=font(16),fill='#20374e')
for i,y in enumerate(seq):d.text((i*W+5,69),f'{y:+}° '+('train'if y in TRAIN else'held'),font=font(16),fill='#20374e')
for i,q in enumerate(rs):
 for j,k in enumerate(['Target','A','B']):
  yy=90+(i*3+j)*(H+26)
  for u,y in enumerate(seq):
   x=u*W
   if (q['case'],y,k)in photos:
    B.paste(Image.fromarray(photos[q['case'],y,k]).resize((W,H)),(x,yy))
   else:d.text((x+5,yy+H//2),'abstain',font=font(20),fill='#7a3941')
   d.text((x+4,yy+H+3),q['actualAuthorNativeEndpoint']['key']+' '+k,font=font(15),fill='#20374e')
B.save(D/'results/actual-viseme-comparison.jpg',quality=91,optimize=True)
W,H=275,275;B2=Image.new('RGB',(6*W,95+9*(H+27)),'#eef1f4');d=ImageDraw.Draw(B2);d.text((10,8),'Actual lips, cavity and dental visibility · true geometry clay and visible triangle wire',font=font(26),fill='#20374e');d.text((10,45),'Same native source topology, no jaw bone or hidden tongue reconstruction. True source and estimated author-native parameters under the same cameras.',font=font(16),fill='#20374e')
for i,q in enumerate(rs):
 for j,k in enumerate(['Target','A','B']):
  yy=95+(i*3+j)*(H+27)
  for z,y in enumerate([0,30,90]):
   for v,s in enumerate([' clay',' wire']):
    x=(2*z+v)*W
    if (q['case'],y,k+s)in photos:B2.paste(Image.fromarray(photos[q['case'],y,k+s]).resize((W,H)),(x,yy))
    d.text((x+5,yy+H+4),f'{q["actualAuthorNativeEndpoint"]["key"]} {k} {y:+} {s}',font=font(15),fill='#20374e')
B2.save(D/'results/actual-oral-geometry-wire.jpg',quality=91,optimize=True)
agg={}
for k in ['A','B']:
 vv=[q['models'][k]for q in rs if k in q['models']]
 if not vv:continue
 gg={n:float(np.mean([v[n]for v in vv]))for n in ['allCoefficientMAE','activeTrueKeyError','heldMeanOuterIoU','heldMeanOuterContourPx','heldMeanCommonOuterDepthMAEMM','heldMeanMouthPositionErrorPx']};gg['selectedRMSMM']=float(np.mean([v['selectedNativeVertexError']['rmsMM']for v in vv]));gg['fullRMSMM']=float(np.mean([v['fullNativeVertexError']['rmsMM']for v in vv]));gg['targetMovedRMSMM']=float(np.mean([v['actualTargetMovedNativeVertexError']['rmsMM']for v in vv]));gg['nativeTeethRMSMM']=float(np.mean([v['actualNativeTeethVertexError']['rmsMM']for v in vv]));gg['heldMouthUnionIoU']=float(np.mean([v['heldFeatureMetrics']['visible_mouth_union']['meanIoUObservedUnionNonempty']for v in vv]));gg['heldMouthDepthMM']=float(np.mean([v['heldMeanCommonMouthDepthMAEMM']for v in vv]));gg['allCasesFit']=len(vv)==3;gg['worstEndpointNewStrictPairs']=max(v['endpointPhysical']['full']['newVsExactAuthor']for v in vv);gg['worstHalfNewStrictPairs']=max(v['halfInterpolationPhysical']['selected']['newVsExactAuthor']for v in vv);gg['sumEndpointNewSelectedPairs']=sum(v['endpointPhysical']['selected']['newVsExactAuthor']for v in vv);gg['sumEndpointNewFullPairs']=sum(v['endpointPhysical']['full']['newVsExactAuthor']for v in vv)
 gg['gates']={'allFit':len(vv)==3,'coefMAE':gg['allCoefficientMAE']<=.03,'activeError':gg['activeTrueKeyError']<=.05,'selectedRMS':gg['selectedRMSMM']<=.25,'trueMovedRMS':gg['targetMovedRMSMM']<=.5,'outerDepth':gg['heldMeanCommonOuterDepthMAEMM']<=.25,'mouthIoU':gg['heldMouthUnionIoU']>=.90,'noNovelEndpointStrict':all(all(v['endpointPhysical'][z]['newVsExactAuthor']==0 for z in ['selected','skin','full','oral_teeth','oral_tongue'])for v in vv),'noNovelHalfStrict':all(all(v['halfInterpolationPhysical'][z]['newVsExactAuthor']==0 for z in ['selected','skin','oral_teeth','oral_tongue'])for v in vv),'eyeTongueExactNonmouthGuard':all(v['actualEyeExactNeutral']and v['actualTongueExactNeutral']and v['nonMouthSkinMaxChangeMM']<=.001 for v in vv)}
 agg[k]=gg
if 'A'in agg and 'B'in agg:
 a,b=agg['A'],agg['B'];relative={'sameAllCases':a['allCasesFit']and b['allCasesFit'],'coefficientNoninferior':b['allCoefficientMAE']<=a['allCoefficientMAE']+.005,'heldDepthNoninferior':b['heldMeanCommonOuterDepthMAEMM']<=a['heldMeanCommonOuterDepthMAEMM']+.05,'selectedRMSNoninferior':b['selectedRMSMM']<=a['selectedRMSMM']+.05,'heldMouthIoUNoninferior':b['heldMouthUnionIoU']>=a['heldMouthUnionIoU']-.02,'novelPhysicalNoninferior':b['sumEndpointNewFullPairs']<=a['sumEndpointNewFullPairs']and b['worstHalfNewStrictPairs']<=a['worstHalfNewStrictPairs']}
else:relative={}
r={'actualFreezeSHA':sha(D/'results/candidate-freeze.json'),'actualTrueNativeTargetLockSHA':sha(D/'truth-private/actual-native-endpoint-targets.json'),'actualOriginalSourceNeutralPhysical':psum(base),'actualAuthorDictionaryInitialModeCorrectCount':sum(q['commonDictionaryModeCorrect']for q in rs),'actualCases':rs,'aggregate':agg,'BvsARelativeGates':relative,'actualAllViewRows':vrows,'boards':{k:sha(D/'results'/k)for k in ['actual-viseme-comparison.jpg','actual-oral-geometry-wire.jpg']},'scope':'Genuine author-native mouth-only endpoint one-hot functions, same exact source known prior and observations. Actual half interpolation sampled stored native shape path, not actual recorded speech or jaw bone, no complete rig motion. Source visibility labels source-assisted, mouth union proxy not exact hidden aperture.'}
(D/'results/evaluation.json').write_text(json.dumps(r,indent=2,ensure_ascii=False,default=lambda x:x.item()if isinstance(x,np.generic)else list(x)));print('actual aggregate',json.dumps(agg,indent=2),'relative',relative,flush=True)
