"""Only after actual coefficient freeze: load original author pose truth and independently render held views."""
from model import *
from base.qa.strict_crossing_gate import exact,cross_exact
from scipy.ndimage import distance_transform_edt
from PIL import ImageDraw,ImageFont
import time
assert (D/'results/candidate-freeze.json').exists() and not (D/'results/evaluation.json').exists()
m=Model();fr=json.loads((D/'results/candidate-freeze.json').read_text());obs=json.loads((D/'observations/observation-lock.json').read_text());assert fr['protocolSHA']==sha(D/'protocol.md')and fr['fitSourceSHA']==sha(D/'fit.py')and fr['actualSourceObservationLockSHA']==sha(D/'observations/observation-lock.json')
truth=json.loads((D/'truth-private/author-targets.json').read_text());assert sha(D/'truth-private/author-targets.json')==obs['privateTruthSealedSHA']
sel=np.unique(m.F);skin=m.componentTI[0];sourceSkin=m.allF[skin]
def mae(a):return float(np.mean(np.abs(a)))
def point_stat(a,b,ids):
 d=np.linalg.norm(a[ids]-b[ids],axis=1)*1000
 return {'N':len(d),'meanMM':float(d.mean()),'rmsMM':float(np.sqrt(np.mean(d*d))),'p95MM':float(np.percentile(d,95)),'maxMM':float(d.max())}
def iou(a,b):
 u=(a|b).sum();return None if not u else float((a&b).sum()/u)
def contour(a,b):
 ea=a&~cv2.erode(a.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool);eb=b&~cv2.erode(b.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
 if not ea.any()or not eb.any():return None
 return float((distance_transform_edt(~ea)[eb].mean()+distance_transform_edt(~eb)[ea].mean())/2)
def physical(P):
 # True original native raw index topology; actual selected source logical triangle-pair IDs stable across all author/candidate poses.
 a=exact(P.astype(float),m.F,np.ones(len(m.F),bool));s=exact(P.astype(float),sourceSkin,np.ones(len(sourceSkin),bool));full=exact(P.astype(float),m.allF,np.ones(len(m.allF),bool))
 q=P[m.F];areas=np.linalg.norm(np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]),axis=1)/2
 # Actual oral and optical-specific strict crossings, not hidden intersections waived.
 by={}
 for lab,ci in [('oral',[5,31]),('eye',[8,9,13,14,17,18]),('ear',[2,3]),('brow',[34,35]),('nose',[52])]:
  ti=np.concatenate([m.componentTI[i]for i in ci]);a0=cross_exact(P,sourceSkin,P,m.allF[ti]);by[lab]=set(map(tuple,a0))
 return {'selected':set(map(tuple,a)),'skin':set(map(tuple,s)),'full':set(map(tuple,full)),'categories':by,'degenerateSelected':int((areas<=1e-12).sum())}
def psum(v,ref=None,neutral=None):
 a={}
 for k in ['selected','skin','full']:
  a[k]={'actualPairs':len(v[k]),'newVsExactAuthor':None if ref is None else len(v[k]-ref[k]),'removedVsExactAuthor':None if ref is None else len(ref[k]-v[k]),'newVsNeutral':None if neutral is None else len(v[k]-neutral[k])}
 a['categories']={k:{'actualPairs':len(q),'newVsExactAuthor':None if ref is None else len(q-ref['categories'][k]),'newVsNeutral':None if neutral is None else len(q-neutral['categories'][k])}for k,q in v['categories'].items()};a['degenerateSelected']=v['degenerateSelected']
 return a
N=physical(m.P);results=[];photos={};roles=['Seed','A','B'];rows=[]
for c in ['case01','case02']:
 tt=truth[c];target=np.load(D/f'truth-private/{c}-nativeP.npy');assert sha(D/f'truth-private/{c}-nativeP.npy')==tt['actualNativeP_SHA']
 tw=np.array([tt['actualNonzeroAuthorWeights'].get(k,0.)for k in KEYS]);assert np.max(abs(m.points(tw)-target))<1e-12
 T=physical(target);P={'Seed':m.P,'Target':target};coeff={'Seed':np.zeros(len(KEYS)),'Target':tw}
 for k in ['A','B']:
  r=next(v for v in fr['cases']if v['case']==c and v['arm']==k);w=np.asarray(r['coefficients']);p=np.load(D/f'results/candidates-private/{c}-{k}-nativeP.npy');assert sha(D/f'results/candidates-private/{c}-{k}-nativeP.npy')==r['nativeCandidatePSHA'] and np.array_equal(p,m.points(w));P[k]=p;coeff[k]=w
 a0={k:physical(p)for k,p in P.items()if k not in ('Seed','Target')};a0.update(Seed=N,Target=T)
 active=np.flatnonzero(np.any(abs(target-m.P)>1e-8,axis=1));print(c,'true active native verts',len(active),'native baseline/target selected pairs',len(N['selected']),len(T['selected']),flush=True)
 for y in TRAIN+HELD:
  a={k:m.render(p,y,extra=True)for k,p in P.items()}
  for n,r in a.items():
   photos[c,y,n]=r['rgb'];photos[c,y,n+' clay']=r['clay'];ww=r['clay'].copy();ww[r['wire']]=[58,76,98];photos[c,y,n+' wire']=ww
  t=a['Target'];vrow={'case':c,'yaw':y,'role':'train'if y in TRAIN else'held','camera':m.camera(y).describe(),'models':{}}
  for k in ['Seed','A','B']:
   q=a[k];ma=t['masks'];mb=q['masks'];common=ma['silhouette']&mb['silhouette'];features={}
   for name in ['lid','iris','brow','mouth','nose']:
    v=ma[name];w=mb[name];features[name]={'trueVisiblePixels':int(v.sum()),'candidateVisiblePixels':int(w.sum()),'IoU':iou(v,w)}
   vrow['models'][k]={'outerIoU':iou(ma['silhouette'],mb['silhouette']),'outerContourPx':contour(ma['silhouette'],mb['silhouette']),'commonVisiblePixels':int(common.sum()),'commonVisibleDepthMAEMM':float(np.mean(abs(t['depth'][common]-q['depth'][common]))*1000),'commonVisibleRGBMAE':float(np.mean(abs(t['rgb'][common].astype(float)-q['rgb'][common].astype(float)))),'feature':features}
  rows.append(vrow)
 res={'case':c,'actualNativeAuthorClipSHA':tt['authorClipSHA'],'actualNativeAuthorClipPath':tt['authorClipPath'],'actualBoundPathRoster':tt['actualBoundPathRoster'],'coefficientOrder':KEYS,'actualTruthWeights':tw.tolist(),'actualNativeTargetActiveVerts':len(active),'models':{}}
 for k in roles:
  w=coeff[k];pp=P[k];r=[q['models'][k]for q in rows if q['case']==c and q['yaw']in HELD]
  # Feature mean over *nonempty source OR candidate*, excludes unobserved both, all same fixed roster groups; report eligible count.
  local=[x['feature'][z]['IoU']for x in r for z in ['lid','iris','brow','mouth']if x['feature'][z]['IoU']is not None]
  res['models'][k]={'weights':w.tolist(),'coefficientMAE':mae(w-tw),'activeCoefficientMAE':mae((w-tw)[tw!=0]),'coefficientMaxError':float(np.max(abs(w-tw))),'nativeSelectedVertices':point_stat(pp,target,sel),'nativeAll4077Vertices':point_stat(pp,target,np.arange(len(target))),'actualTargetMovedVertices':point_stat(pp,target,active),'heldMeanOuterIoU':float(np.mean([x['outerIoU']for x in r])),'heldMeanContourPx':float(np.mean([x['outerContourPx']for x in r])),'heldMeanCommonDepthMAEMM':float(np.mean([x['commonVisibleDepthMAEMM']for x in r])),'heldMeanCommonRGBMAE':float(np.mean([x['commonVisibleRGBMAE']for x in r])),'heldLocalFeatureIoU':float(np.mean(local)),'heldObservedFeatureCount':len(local),'physical':psum(a0[k],T,N)}
 res['actualNativeOriginalTargetPhysical']=psum(T,None,N)
 results.append(res)
# Board actual source-texture and clay, all source presets two rows with fixed same camera.
W,H=232,232;fnt=lambda n:ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',n);seq=[0,90,-30,30,-60,60,-90];B=Image.new('RGB',(W*len(seq),100+8*(H+25)),'#eef1f4');dr=ImageDraw.Draw(B)
dr.text((10,8),'Akane native author expressions · actual parameter inference',font=fnt(29),fill='#263b50')
dr.text((10,48),'Original CC0 source texture on actual mesh. A = silhouette only; B = same + visible local masks. Train 0/+90; others genuine held.',font=fnt(18),fill='#263b50')
for i,y in enumerate(seq):dr.text((i*W+4,80),f'{y:+}° '+('train'if y in TRAIN else'held'),font=fnt(16),fill='#263b50')
for ci,c in enumerate(['case01','case02']):
 for j,n in enumerate(['Target','Seed','A','B']):
  yy=100+(ci*4+j)*(H+25)
  for i,y in enumerate(seq):
   im=Image.fromarray(photos[c,y,n]);B.paste(im.resize((W,H)),(i*W,yy));dr.text((i*W+4,yy+H+3),f'{c} · {n}',font=fnt(15),fill='#263b50')
B.save(D/'results/actual-held-expression-board.jpg',quality=91,optimize=True)
W,H=270,270;seq=[0,30,90];B2=Image.new('RGB',(6*W,100+6*(H+27)),'#eef1f4');dd=ImageDraw.Draw(B2)
dd.text((10,7),'True native geometry, not texture-only expression · original author vs fitted native deltas',font=fnt(26),fill='#263b50');dd.text((10,43),'Actual geometric clay (left) and genuine visible wire (right), source and fitted arrays under fixed cameras.',font=fnt(18),fill='#263b50')
for ci,c in enumerate(['case01','case02']):
 for j,n in enumerate(['Target','A','B']):
  yy=100+(ci*3+j)*(H+27)
  for i,y in enumerate(seq):
   for z,lab in enumerate([' clay',' wire']):
    xx=(2*i+z)*W;B2.paste(Image.fromarray(photos[c,y,n+lab]).resize((W,H)),(xx,yy));dd.text((xx+4,yy+H+3),f'{c} {n} {y:+}° {lab}',font=fnt(15),fill='#263b50')
B2.save(D/'results/actual-geometry-board.jpg',quality=91,optimize=True)
ag={}
for k in roles:
 vv=[r['models'][k]for r in results];ag[k]={q:float(np.mean([a[q]for a in vv]))for q in ['coefficientMAE','activeCoefficientMAE','heldMeanOuterIoU','heldMeanContourPx','heldMeanCommonDepthMAEMM','heldMeanCommonRGBMAE','heldLocalFeatureIoU']}
 ag[k]['meanSelectedVertexRMSMM']=float(np.mean([a['nativeSelectedVertices']['rmsMM']for a in vv]));ag[k]['meanAllNativeVertexRMSMM']=float(np.mean([a['nativeAll4077Vertices']['rmsMM']for a in vv]));ag[k]['meanTrueMovedVertexRMSMM']=float(np.mean([a['actualTargetMovedVertices']['rmsMM']for a in vv]))
A,Bb=ag['A'],ag['B']
def reduce(k):return (A[k]-Bb[k])/A[k]if A[k]>1e-12 else None
gates={'meanCoefficientMAEAbsolute':Bb['coefficientMAE']<=.1,'meanCoefficientMAEReduction':reduce('coefficientMAE')>=.3 if reduce('coefficientMAE')is not None else False,'meanActiveCoefficientMAEAbsolute':Bb['activeCoefficientMAE']<=.15,'selectedVertexRMSRelative':reduce('meanSelectedVertexRMSMM')>=.3 if reduce('meanSelectedVertexRMSMM')is not None else False,'fullOriginalVertexRMSRelative':reduce('meanAllNativeVertexRMSMM')>=.3 if reduce('meanAllNativeVertexRMSMM')is not None else False,'heldDepthRelative':reduce('heldMeanCommonDepthMAEMM')>=.3 if reduce('heldMeanCommonDepthMAEMM')is not None else False,'heldOuterIoUNoninferior':Bb['heldMeanOuterIoU']>=A['heldMeanOuterIoU']-.01,'heldLocalMaskIoUGain':Bb['heldLocalFeatureIoU']>=A['heldLocalFeatureIoU']+.1,'selectedVertexRMSAbsolute':Bb['meanSelectedVertexRMSMM']<=1,'heldDepthAbsolute':Bb['heldMeanCommonDepthMAEMM']<=1,'physicalNewSelectedPairsZeroEveryCase':all(r['models']['B']['physical']['selected']['newVsExactAuthor']==0 for r in results),'physicalNewSkinPairsZeroEveryCase':all(r['models']['B']['physical']['skin']['newVsExactAuthor']==0 for r in results),'physicalNewFullPairsZeroEveryCase':all(r['models']['B']['physical']['full']['newVsExactAuthor']==0 for r in results)}
out={'actualCandidateFreezeSHA':sha(D/'results/candidate-freeze.json'),'truthOriginalAuthorClipLockSHA':sha(D/'truth-private/author-targets.json'),'actualSourceNativeFBXSHA':m.rawSHA,'actualOriginalSourceTextureSHA':m.textureSHA,'actualNumericalScope':'Same actual native topology and shape keys; source-assisted visible masks, fixed true cameras, exact author expression source; no new posed rig, no automatic landmarks or generalization. Physical strict pair IDs exact compared to actual native author pose, original embedded source contacts retained, not all are visibly bad. Held is independent camera only.','nativeSelectedTriangleCount':len(m.F),'nativeFullHeadTriangleCount':len(m.allF),'actualNativeNeutralPhysical':psum(N),'cases':results,'aggregate':ag,'gates':gates,'actualAllViewRows':rows,'boards':{k:sha(D/'results'/k)for k in ['actual-held-expression-board.jpg','actual-geometry-board.jpg']}}
(D/'results/evaluation.json').write_text(json.dumps(out,indent=2,ensure_ascii=False,default=lambda x:x.item()if isinstance(x,np.generic)else list(x)))
print('aggregate',json.dumps(ag,indent=2),'gates',gates,flush=True)
