"""After actual 5-signed-control candidate freeze: true native source P/weights and held evaluation only."""
from identity_model import *
from measurements import mask_stats
from base.qa.render_views import faces_us
from base.qa.strict_crossing_gate import exact,cross_exact
from scipy.ndimage import distance_transform_edt
from PIL import ImageDraw,ImageFont
import time
fr=json.loads((D/'results/candidate-freeze.json').read_text());obs=json.loads((D/'observations/observation-lock.json').read_text());assert fr['protocolSHA']==sha(D/'protocol.md')and fr['fitSourceSHA']==sha(D/'fit.py')and fr['sourceObservationLockSHA']==sha(D/'observations/observation-lock.json')
tt=json.loads((D/'truth-private/author-native-targets.json').read_text());assert sha(D/'truth-private/author-native-targets.json')==obs['privateOriginalAuthorTargetsLockSHA']
m=Identity();F0=m.allF[m.componentTI[0]];eyeF=m.allF[np.concatenate([m.componentTI[i]for i in [12,13,20,21,26,28,30,31,32,35,36,37,38,39,40]])];oralF=m.allF[np.concatenate([m.componentTI[i]for i in [3,6,9]])];P0=m.P;sel=m.sel
origAnterior=P0[m.F].mean(1)[:,2]>=.025
def iou(a,b):
 u=(a|b).sum();return None if not u else float((a&b).sum()/u)
def contour(a,b):
 ea=a&~cv2.erode(a.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool);eb=b&~cv2.erode(b.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
 if not ea.any()or not eb.any():return None
 return float((distance_transform_edt(~ea)[eb].mean()+distance_transform_edt(~eb)[ea].mean())/2)
def point_stats(p,t,ids):
 d=np.linalg.norm(p[ids]-t[ids],axis=1)*1000
 return {'N':len(d),'meanMM':float(d.mean()),'rmsMM':float(np.sqrt((d*d).mean())),'p95MM':float(np.percentile(d,95)),'maxMM':float(d.max())}
cache={};access=[]
def physical(p,label):
 # Strict true indexed source positions, exact byte-repeat only shared. Cache cannot turn approximate values into exact matches.
 key=hashlib.sha256(np.ascontiguousarray(p,dtype=np.float64).tobytes()).hexdigest()
 if key in cache:access.append({'label':label,'actualPBytesSHA':key,'reusedExactBytes':True});return cache[key]
 def pairs(T):return set(map(tuple,exact(p.astype(float),T,np.ones(len(T),bool))))
 r={'skin':pairs(F0),'selected':pairs(m.F),'skin_eye':set(map(tuple,cross_exact(p,F0,p,eyeF))),'skin_oral':set(map(tuple,cross_exact(p,F0,p,oralF)))}
 t=p[m.F];r['actualSelectedDegenerate']=int((np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)/2<=1e-12).sum());cache[key]=r;access.append({'label':label,'actualPBytesSHA':key,'reusedExactBytes':False});return r
def psum(a,b=None):
 return {k:({'pairs':len(v),'novelVsExactAuthor':None if b is None else len(v-b[k]),'removedVsExactAuthor':None if b is None else len(b[k]-v)}if isinstance(v,set)else v)for k,v in a.items()}
expr={'identity':None,'nativeBlink':'vrc_blink','nativeJawOpen':'jawOpen'}
assert all(k in m.G['shapes']for k in expr.values()if k)
base=physical(P0,'original unmodified source neutral');photos={};rows=[];result=[]
for c in fr['cases']:
 case=c['case'];truth=tt[case];w0=np.array(truth['signedFamilyVector']);T=np.load(D/f'truth-private/{case}-actual-nativeP.npy');assert sha(D/f'truth-private/{case}-actual-nativeP.npy')==truth['sourceTrueNativePSHA']and np.array_equal(T,m.points(w0));active=np.flatnonzero(np.linalg.norm(T-P0,axis=1)>1e-8)
 ps={'Target':T,'Seed':P0};ws={'Seed':np.zeros(5),'Target':w0}
 for a in c['arms']:
  if 'candidateSHA'not in a:continue
  w=np.array(a['w']);p=np.load(D/f'results/candidates-private/{case}-{a["arm"]}-P.npy');assert sha(D/f'results/candidates-private/{case}-{a["arm"]}-P.npy')==a['candidateSHA']and np.array_equal(p,m.points(w));ps[a['arm']]=p;ws[a['arm']]=w
 st={}
 for name,k in expr.items():
  delta=np.zeros_like(P0)if k is None else m.G['shapes'][k];tp=physical(T+delta,case+' author '+name);r={'actualAuthor':psum(tp)}
  # Actual native shape + original expression dP, no expression coefficient fitting or source key alterations.
  for a,p in ps.items():
   if a not in ['A','B']:continue
   pp=p+delta;r[a]=psum(physical(pp,case+' '+a+' '+name),tp)
  st[name]=r
 print(case,'true key',truth['actualNativeAuthorIdentityKey'],'physical identity/new',{
   a:{k:q['novelVsExactAuthor'] for k,q in st['identity'][a].items()if isinstance(q,dict)}for a in ('A','B')},flush=True)
 for y in TRAIN+HELD:
  render={name:m.render(p,y,True)for name,p in ps.items()};t=render['Target'];cam=m.camera(y)
  anterior={}
  for name,r in render.items():
   h=r['hit'];valid=origAnterior&faces_us(cam(ps[name]),m.F);a=(h>=0)&valid[np.maximum(h,0)];anterior[name]=a
   photos[case,y,name]=r['rgb'];clay0=r['clay'].copy();photos[case,y,name+' clay']=clay0.copy();clay0[r['wire']]=[57,78,97];photos[case,y,name+' wire']=clay0
  qrow={}
  for name in ['Seed','A','B']:
   if name not in render:continue
   r=render[name];a=t['masks'];b=r['masks'];com=anterior['Target']&anterior[name];sem={}
   near='pos'if y>=0 else 'neg'
   group=[(f'iris_{near}',24),(f'brow_{near}',16),(f'lid_{near}',24),('nose',6),('mouth',8)]
   if y==0:group=[('iris_pos',32),('iris_neg',32),('brow_pos',16),('brow_neg',16),('lid_pos',24),('lid_neg',24),('nose',6),('mouth',8)]
   for k,n in group:
    aa,bb=a[k],b[k];sa,sb=mask_stats(aa,n),mask_stats(bb,n)
    sem[k]={'actualTrueVisiblePixels':int(aa.sum()),'actualCandidateVisiblePixels':int(bb.sum()),'IoU':iou(aa,bb),'centerPxError':None if sa is None or sb is None else float(np.linalg.norm([sa['x']-sb['x'],sa['y']-sb['y']])),'robustExtentErrorPx':None if sa is None or sb is None else [abs(sa['w']-sb['w']),abs(sa['h']-sb['h'])]}
   qrow[name]={'partialSourceMaskIoU':iou(a['outer'],b['outer']),'partialSourceContourPx':contour(a['outer'],b['outer']),'actualAnteriorTrueVisiblePixels':int(anterior['Target'].sum()),'actualAnteriorCandidateVisiblePixels':int(anterior[name].sum()),'actualCommonAnteriorPixels':int(com.sum()),'commonAnteriorDepthMAEMM':None if not com.any()else float(np.mean(abs(t['dep'][com]-r['dep'][com]))*1000),'actualWinnerAlphaUnder128Source':int((t['alpha'][a['outer']]<128).sum()),'actualWinnerAlphaUnder128Candidate':int((r['alpha'][b['outer']]<128).sum()),'actualVisibleSemantic':sem}
  rows.append({'case':case,'yaw':y,'role':'train'if y in TRAIN else'held','camera':cam.describe(),'models':qrow})
 # Original inherited expression stress visual front+oblique only, no additional optimization.
 for ext,key in expr.items():
  if key is None:continue
  delta=m.G['shapes'][key]
  for name in ['Target','A','B']:
   if name not in ps:continue
   for y in [0,30]:
    v=m.render(ps[name]+delta,y,True);photos[case,y,name+' '+ext]=v['rgb'];photos[case,y,name+' '+ext+' clay']=v['clay']
 r={'case':case,'actualAuthorTarget':truth,'actualTargetMovedNativeV':len(active),'actualNativeIdentityAndExpressionPhysical':st,'models':{}}
 for name,p in ps.items():
  if name=='Target':continue
  w=ws[name];v=[q['models'][name]for q in rows if q['case']==case and q['yaw']in HELD];sem=[x for q in v for x in q['actualVisibleSemantic'].values()if x['IoU']is not None];ce=[x['centerPxError']for x in sem if x['centerPxError']is not None];dm=[q['commonAnteriorDepthMAEMM']for q in v if q['commonAnteriorDepthMAEMM']is not None]
  r['models'][name]={'w':w.tolist(),'signedCoefficientMAE':float(np.mean(abs(w-w0))),'trueActiveSignedCoefficientError':float(np.mean(abs(w[w0!=0]-w0[w0!=0]))),'skinVertexRMS':point_stats(p,T,m.skin),'selectedVertexRMS':point_stats(p,T,sel),'allOriginalNativeVertexRMS':point_stats(p,T,np.arange(len(T))),'trueTargetMovedVertexRMS':point_stats(p,T,active),'heldMeanCommonAnteriorDepthMAEMM':float(np.mean(dm)),'heldMeanPartialSourceMaskIoU':float(np.mean([q['partialSourceMaskIoU']for q in v])),'heldMeanVisibleSemanticMaskIoU':float(np.mean([x['IoU']for x in sem])),'heldMeanVisibleSemanticCenterPxError':None if not ce else float(np.mean(ce)),'heldQualifiedSemanticCenterRows':len(ce),'heldVisibleSemanticUnionRows':len(sem),'heldActualCommonAnteriorPixels':[q['actualCommonAnteriorPixels']for q in v],'heldAlphaAnomalyTotal':sum(q['actualWinnerAlphaUnder128Source']+q['actualWinnerAlphaUnder128Candidate']for q in v)}
 result.append(r)
# Actual source/seed/A/B ordinary render board at fixed cameras. Missing posterior deliberately remains visible.
W,H=215,250;seq=[0,90,-30,30,-60,60,-90];font=lambda n:ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',n);B=Image.new('RGB',(7*W,95+16*(H+25)),'#eef1f4');d=ImageDraw.Draw(B);d.text((10,8),'Sick anterior · actual native identity parameter inference',font=font(27),fill='#20384e');d.text((10,43),'A sparse contours; B same +13 visible semantic sizes. Actual original incomplete posterior only, no skull reconstruction.',font=font(18),fill='#20384e')
for i,y in enumerate(seq):d.text((i*W+4,72),f'{y:+}° '+('train'if y in TRAIN else'held'),font=font(16),fill='#20384e')
for ci,q in enumerate(result):
 for j,name in enumerate(['Target','Seed','A','B']):
  yy=95+(ci*4+j)*(H+25)
  for i,y in enumerate(seq):
   p=Image.fromarray(photos[q['case'],y,name]);B.paste(p.resize((W,H)),(i*W,yy));d.text((i*W+3,yy+H+3),q['actualAuthorTarget']['actualNativeAuthorIdentityKey'].replace('Option_','').replace('Eye_','Eye ')+f' {name}',font=font(13),fill='#20384e')
B.save(D/'results/actual-identity-comparison.jpg',quality=89,optimize=True)
W,H=228,240;B2=Image.new('RGB',(6*W,95+12*(H+26)),'#eef1f4');d=ImageDraw.Draw(B2);d.text((10,8),'True original native anterior geometry: actual source versus A/B',font=font(25),fill='#20384e');d.text((10,43),'Actual flat face normals and visible triangle wire, exact same cameras. Original rear opening retained, never filled.',font=font(17),fill='#20384e')
for ci,q in enumerate(result):
 for j,name in enumerate(['Target','A','B']):
  yy=95+(ci*3+j)*(H+26)
  for i,y in enumerate([0,30,90]):
   for v,s in enumerate([' clay',' wire']):
    x=(2*i+v)*W;B2.paste(Image.fromarray(photos[q['case'],y,name+s]).resize((W,H)),(x,yy));d.text((x+4,yy+H+3),f'{q["case"]} {name} {y:+}°{s}',font=font(14),fill='#20384e')
B2.save(D/'results/actual-identity-clay-wire.jpg',quality=89,optimize=True)
W,H=220,240;B3=Image.new('RGB',(6*W,90+8*(H+26)),'#eef1f4');d=ImageDraw.Draw(B3);d.text((10,8),'Unmodified inherited native expressions on inferred identities',font=font(26),fill='#20384e');d.text((10,43),'Actual original source key vrc_blink or jawOpen +1 superposed; not independent author preset or complete rig motion.',font=font(17),fill='#20384e')
for ci,q in enumerate(result):
 for j,st in enumerate(['nativeBlink','nativeJawOpen']):
  yy=90+(ci*2+j)*(H+26)
  for i,name in enumerate(['Target','A','B']):
   for v,y in enumerate([0,30]):
    x=(2*i+v)*W;B3.paste(Image.fromarray(photos[q['case'],y,name+' '+st]).resize((W,H)),(x,yy));d.text((x+4,yy+H+3),f'{q["case"]} {name} {st} {y:+}',font=font(13),fill='#20384e')
B3.save(D/'results/actual-native-expression-check.jpg',quality=89,optimize=True)
agg={}
for a in ['Seed','A','B']:
 v=[r['models'][a]for r in result];x={k:float(np.mean([i[k]for i in v]))for k in ['signedCoefficientMAE','trueActiveSignedCoefficientError','heldMeanCommonAnteriorDepthMAEMM','heldMeanPartialSourceMaskIoU','heldMeanVisibleSemanticMaskIoU','heldMeanVisibleSemanticCenterPxError']};x['selectedVertexRMSMM']=float(np.mean([i['selectedVertexRMS']['rmsMM']for i in v]));x['allOriginalVertexRMSMM']=float(np.mean([i['allOriginalNativeVertexRMS']['rmsMM']for i in v]));x['trueTargetMovedVertexRMSMM']=float(np.mean([i['trueTargetMovedVertexRMS']['rmsMM']for i in v]));x['heldAlphaAnomalyTotal']=sum(i['heldAlphaAnomalyTotal']for i in v)
 if a!='Seed':
  p=[q['actualNativeIdentityAndExpressionPhysical'][s][a]for q in result for s in expr];x['actualMaxNewSelectedStrictPairs']=max(q['selected']['novelVsExactAuthor']for q in p);x['actualMaxNewSkinStrictPairs']=max(q['skin']['novelVsExactAuthor']for q in p);x['actualTotalNewSelectedStrictPairs']=sum(q['selected']['novelVsExactAuthor']for q in p);x['actualTotalNewSkinStrictPairs']=sum(q['skin']['novelVsExactAuthor']for q in p)
  x['gates']={'signedCoefficientMAE':x['signedCoefficientMAE']<=.1,'activeSignedError':x['trueActiveSignedCoefficientError']<=.15,'selectedRMS':x['selectedVertexRMSMM']<=.75,'targetMovedRMS':x['trueTargetMovedVertexRMSMM']<=1,'heldAnteriorDepth':x['heldMeanCommonAnteriorDepthMAEMM']<=.75,'noNovelSkinOrSelectedPairsAllStates':x['actualMaxNewSelectedStrictPairs']==x['actualMaxNewSkinStrictPairs']==0}
 agg[a]=x
a,b=agg['A'],agg['B']
def gain(k):return None if a[k]==0 else (a[k]-b[k])/a[k]
rg={'coeff20percentGain':None if a['signedCoefficientMAE']==0 else gain('signedCoefficientMAE')>=.2,'selected20percentGain':None if a['selectedVertexRMSMM']==0 else gain('selectedVertexRMSMM')>=.2,'moved20percentGain':None if a['trueTargetMovedVertexRMSMM']==0 else gain('trueTargetMovedVertexRMSMM')>=.2,'coeffNoninferior':b['signedCoefficientMAE']<=a['signedCoefficientMAE']+.02,'selectedNoninferior':b['selectedVertexRMSMM']<=a['selectedVertexRMSMM']+.10,'heldDepthNoninferior':b['heldMeanCommonAnteriorDepthMAEMM']<=a['heldMeanCommonAnteriorDepthMAEMM']+.10,'semanticNoninferior':b['heldMeanVisibleSemanticMaskIoU']>=a['heldMeanVisibleSemanticMaskIoU']-.02}
out={'actualCandidateFreezeSHA':sha(D/'results/candidate-freeze.json'),'actualTrueAuthorTargetsLockSHA':sha(D/'truth-private/author-native-targets.json'),'evaluatorROILockSHA':sha(D/'source/evaluator-roi-lock.md'),'actualOriginalSourceNeutralPhysical':psum(base),'actualCases':result,'aggregate':agg,'relativeGates':rg,'actualAllSourceAndCandidateViews':rows,'actualPhysicalCacheAccounting':{'computed':len(cache),'reads':access},'boards':{k:sha(D/'results'/k)for k in ['actual-identity-comparison.jpg','actual-identity-clay-wire.jpg','actual-native-expression-check.jpg']},'scope':'Original incomplete Sick anterior only, known source author native endpoint dP, same source identity known basis; not full skull or unknown role. Original native expression dP stress same unchanged; strict sample contact IDs not full motion.'}
(D/'results/evaluation.json').write_text(json.dumps(out,indent=2,ensure_ascii=False,default=lambda a:a.item()if isinstance(a,np.generic)else list(a)))
print('actual aggregate',json.dumps(agg,indent=2),'relative',rg,flush=True)
