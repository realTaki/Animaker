"""After immutable C freeze: original actual truth, historical held and fresh source qualification only."""
from pathlib import Path
import sys,json,hashlib,ast,numpy as np,cv2
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import distance_transform_edt
D=Path(__file__).resolve().parent;O=D.parent;sys.path.insert(0,str(O))
from model import Model,KEYS,TRAIN,HELD
from aperture_math import measure_aperture,classify
from base.qa.strict_crossing_gate import exact,cross_exact
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
C=json.loads((D/'results/C-freeze.json').read_text());assert C['fitSourceSHA']==sha(D/'fitC.py') and C['apertureCoreSHA']==sha(D/'aperture_math.py') and C['prospectiveProtocolSHA']==sha(D/'protocol-prospective.md')
old=json.loads((O/'results/evaluation.json').read_text());of=json.loads((O/'results/candidate-freeze.json').read_text());truth=json.loads((O/'truth-private/author-targets.json').read_text());fresh=json.loads((D/'truth-private/author-target.json').read_text());fl=json.loads((D/'observations/fresh-lock.json').read_text());assert sha(D/'truth-private/author-target.json')==fl['privateTruthSHA'];assert sha(O/'truth-private/author-targets.json')==old['truthOriginalAuthorClipLockSHA']
m=Model();sel=np.unique(m.F);skin=m.componentTI[0];sourceSkin=m.allF[skin]
# Execute only original frozen pure independent metric function definitions, not original driver or solver.
tree=ast.parse((O/'evaluate.py').read_text());ns={'np':np,'cv2':cv2,'m':m,'sourceSkin':sourceSkin,'distance_transform_edt':distance_transform_edt,'exact':exact,'cross_exact':cross_exact};keep=['mae','point_stat','iou','contour','physical','psum']
for n in tree.body:
 if isinstance(n,ast.FunctionDef)and n.name in keep:exec(compile(ast.Module(body=[n],type_ignores=[]),str(O/'evaluate.py'),'exec'),ns)
mae,point_stat,iou,contour,physical,psum=[ns[k]for k in keep]
N=physical(m.P);results=[];photos={};rows=[]
for rr in C['cases']:
 c=rr['case']
 if rr['status']!='fit':
  if c=='case03':
   print('fresh',c,'actual qualification',rr['status'],flush=True)
   results.append({'case':c,'status':rr['status'],'actualFreshAuthorSHA':fresh['actualSourceClipSHA'],'freshClipPath':fresh['actualSourceClipPath'],'sourceApertureClass':rr['sourceApertureClass'],'sourceApertureMeasures':rr['sourceApertureMeasures'],'trueNonzeroAuthorKeysAfterFreeze':fresh['actualAuthorTrueNonzeroWeights'],'unknownBasisKeys':sorted(set(fresh['actualAuthorTrueNonzeroWeights'])-set(KEYS)),'candidateBuilt':False,'heldRendered':False})
  else:results.append({'case':c,'status':rr['status']})
  continue
 # Original two prior author poses case01/case02, source true P accessed only here.
 assert c in ('case01','case02')
 tt=truth[c];target=np.load(O/f'truth-private/{c}-nativeP.npy');assert sha(O/f'truth-private/{c}-nativeP.npy')==tt['actualNativeP_SHA'];tw=np.array([tt['actualNonzeroAuthorWeights'].get(k,0.)for k in KEYS])
 w=np.array(rr['coefficients']);p=np.load(D/f'results/candidate-private/{c}-C-nativeP.npy');assert sha(D/f'results/candidate-private/{c}-C-nativeP.npy')==rr['nativeCandidatePSHA'] and np.array_equal(p,m.points(w))
 tphys=physical(target);cphys=physical(p);phys=psum(cphys,tphys,N)
 print(c,'true selected strict',phys['selected'],'full',phys['full'],flush=True)
 active=np.flatnonzero(np.any(abs(target-m.P)>1e-8,axis=1));P={'Target':target,'C':p}
 for k in ['A','B']:
  z=next(q for q in of['cases']if q['case']==c and q['arm']==k);pp=np.load(O/f'results/candidates-private/{c}-{k}-nativeP.npy');assert sha(O/f'results/candidates-private/{c}-{k}-nativeP.npy')==z['nativeCandidatePSHA'];P[k]=pp
 for y in TRAIN+HELD:
  a={k:m.render(pp,y,extra=True)for k,pp in P.items()}
  for k,z in a.items():photos[c,y,k]=z['rgb'];photos[c,y,k+' clay']=z['clay'];ww=z['clay'].copy();ww[z['wire']]=[58,76,98];photos[c,y,k+' wire']=ww
  t=a['Target'];q=a['C'];ma=t['masks'];mb=q['masks'];co=ma['silhouette']&mb['silhouette'];features={}
  for key in ['lid','iris','brow','mouth','nose']:
   features[key]={'trueVisiblePixels':int(ma[key].sum()),'candidateVisiblePixels':int(mb[key].sum()),'IoU':iou(ma[key],mb[key])}
  row={'case':c,'yaw':y,'role':'train'if y in TRAIN else 'historical regression (previously exposed)','actual':{'outerIoU':iou(ma['silhouette'],mb['silhouette']),'outerContourPx':contour(ma['silhouette'],mb['silhouette']),'commonVisiblePixels':int(co.sum()),'commonVisibleDepthMAEMM':float(np.mean(abs(t['depth'][co]-q['depth'][co]))*1000),'commonVisibleRGBMAE':float(np.mean(abs(t['rgb'][co].astype(float)-q['rgb'][co].astype(float)))),'feature':features}}
  rows.append(row)
 z=[q['actual']for q in rows if q['case']==c and q['yaw']in HELD];loc=[q['feature'][k]['IoU']for q in z for k in ['lid','iris','brow','mouth']if q['feature'][k]['IoU']is not None]
 results.append({'case':c,'status':'fit','actualAuthorTruthWeights':tw.tolist(),'actualCWeights':w.tolist(),'coefficientMAE':mae(w-tw),'activeCoefficientMAE':mae((w-tw)[tw!=0]),'actualNativeSelectedVertices':point_stat(p,target,sel),'actualNativeAll4077Vertices':point_stat(p,target,np.arange(len(target))),'actualTargetMovedVertices':point_stat(p,target,active),'historicalMeanOuterIoU':float(np.mean([q['outerIoU']for q in z])),'historicalMeanContourPx':float(np.mean([q['outerContourPx']for q in z])),'historicalMeanCommonDepthMAEMM':float(np.mean([q['commonVisibleDepthMAEMM']for q in z])),'historicalMeanCommonRGBMAE':float(np.mean([q['commonVisibleRGBMAE']for q in z])),'historicalLocalFeatureIoU':float(np.mean(loc)),'historicalObservedFeatureCount':len(loc),'physical':phys,'actualSourceClass':rr['sourceApertureClass'],'actualFinalCClass':rr['actualFinalApertureClass'],'actualFinalCVisibleAperture':rr['actualFinalApertureMeasures']})
W,H=222,222;seq=[0,90,-30,30,-60,60,-90];font=lambda n:ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',n);B=Image.new('RGB',(7*W,100+8*(H+27)),'#eef1f4');dr=ImageDraw.Draw(B);dr.text((10,8),'Q2/e20 follow-up C · actual function category + native continuous strength',font=font(27),fill='#23384e');dr.text((10,45),'Same author and source 2D pixels; 0/+90 train; all five other old cameras now historical regression. Actual source texture on real mesh.',font=font(17),fill='#23384e')
for i,y in enumerate(seq):dr.text((i*W+4,78),f'{y:+}° '+('train'if y in TRAIN else'historical'),font=font(16),fill='#23384e')
for ci,c in enumerate(['case01','case02']):
 for j,n in enumerate(['Target','A','B','C']):
  yy=100+(ci*4+j)*(H+27)
  for i,y in enumerate(seq):B.paste(Image.fromarray(photos[c,y,n]).resize((W,H)),(i*W,yy));dr.text((i*W+4,yy+H+3),f'{c} · {n}',font=font(15),fill='#23384e')
B.save(D/'results/actual-C-comparison.jpg',quality=91,optimize=True)
# Actual closeup focus on source vs actual C eye shape and real clay; fresh abstention source panels only.
W,H=300,300; B2=Image.new('RGB',(6*W,2*(H+32)+H+110),'#eef1f4');d=ImageDraw.Draw(B2);d.text((10,8),'Actual observed function family distinction: source, prior unrestricted B, constrained C',font=font(26),fill='#23384e');d.text((10,45),'Top: original texture geometry, next: actual clay. Bottom fresh original author wink source only, prelocked asymmetric abstain.',font=font(18),fill='#23384e')
for ci,c in enumerate(['case01','case02']):
 for j,n in enumerate(['Target','B','C']):
  x=(ci*3+j)*W
  for i,n2 in enumerate([n,n+' clay']):
   y=85+i*(H+32);B2.paste(Image.fromarray(photos[c,0,n2]).resize((W,H)),(x,y));d.text((x+6,y+H+4),f'{c} {n2}',font=font(16),fill='#23384e')
y=85+2*(H+32)
for i,v in enumerate(TRAIN):B2.paste(Image.open(D/f'observations/case03-{v}-rgb.png').resize((W,H)),(i*W,y))
d.text((628,y+30),'case03: actual fresh author wink',font=font(25),fill='#23384e');d.text((628,y+72),'One eye open, one entirely closed; observed class ambiguous/asymmetric.',font=font(20),fill='#23384e');d.text((628,y+105),'Prelocked C abstains. No fitted result, no held rendering.',font=font(20),fill='#23384e')
B2.save(D/'results/actual-C-geometry-fresh-abstention.jpg',quality=91,optimize=True)
a=[q for q in results if q['status']=='fit'];ag={k:float(np.mean([q[k]for q in a]))for k in ['coefficientMAE','activeCoefficientMAE','historicalMeanOuterIoU','historicalMeanContourPx','historicalMeanCommonDepthMAEMM','historicalLocalFeatureIoU']}
ag.update(meanSelectedVertexRMSMM=float(np.mean([q['actualNativeSelectedVertices']['rmsMM']for q in a])),meanFullVertexRMSMM=float(np.mean([q['actualNativeAll4077Vertices']['rmsMM']for q in a])),meanTrueMovedVertexRMSMM=float(np.mean([q['actualTargetMovedVertices']['rmsMM']for q in a])))
b=old['aggregate']['B'];gates={'meanCoeffAbsolute':ag['coefficientMAE']<=.1,'meanActiveAbsolute':ag['activeCoefficientMAE']<=.15,'selectedRMSAbsolute':ag['meanSelectedVertexRMSMM']<=1,'historicalDepthAbsolute':ag['historicalMeanCommonDepthMAEMM']<=1,'historicalLocalNoninferior':ag['historicalLocalFeatureIoU']>=b['heldLocalFeatureIoU']-.02,'historicalOuterNoninferior':ag['historicalMeanOuterIoU']>=b['heldMeanOuterIoU']-.01,'actualExactSourceClassBoth':all(q['actualSourceClass']['class']==q['actualFinalCClass']['class']for q in a),'zeroNovelSelectedPhysical':all(q['physical']['selected']['newVsExactAuthor']==0 for q in a),'zeroNovelSkinPhysical':all(q['physical']['skin']['newVsExactAuthor']==0 for q in a),'zeroNovelFullPhysical':all(q['physical']['full']['newVsExactAuthor']==0 for q in a)}
out={'originalEvaluationSHA':sha(O/'results/evaluation.json'),'CFreezeSHA':sha(D/'results/C-freeze.json'),'actualHistoricalCasesAndFreshQualification':results,'historicalAllViewRows':rows,'aggregateC':ag,'originalB':b,'gates':gates,'notes':'Same two identities and author poses, old five held views historical regression; fresh updated wink source qualified asymmetric and abstained, no new candidate or held rendering. No independent full new source fitting success. C joint observed aperture category + restricted hypotheses, not separate factor causal attribution. Same native source topology/morphs.' ,'boards':{k:sha(D/'results'/k)for k in ['actual-C-comparison.jpg','actual-C-geometry-fresh-abstention.jpg']}}
(D/'results/evaluationC.json').write_text(json.dumps(out,indent=2,ensure_ascii=False,default=lambda x:x.item()if isinstance(x,np.generic)else list(x)));print('C aggregate',json.dumps(ag,indent=2),'gates',gates,flush=True)
