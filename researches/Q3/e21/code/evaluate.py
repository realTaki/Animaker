"""Postfreeze actual geometry and new held camera evaluation, source truth never used in fitter."""
import os
from pathlib import Path
import json,hashlib,time,ast,sys,collections
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.stats import qmc
from scipy.spatial import cKDTree
from scipy.ndimage import binary_erosion,distance_transform_edt
D=Path(__file__).parent;R=Path(os.environ['ANIMAKE_REPO']).resolve(strict=True);sys.path.insert(0,str(R/'base/qa'))
from render_views import Camera,raster,clay,visible_edges
from strict_crossing_gate import exact,cross_exact,mesh
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
s=ast.parse(Path(os.environ['ANIMAKE_EAR_EVAL_SOURCE']).resolve(strict=True).read_text());need={'closest','sample','areas','stats','area_norm'}
exec(compile(ast.Module(body=[x for x in s.body if isinstance(x,ast.FunctionDef)and x.name in need],type_ignores=[]),'true_metric','exec'))
def cam(q,y,p=0):
 c=q['cameras'][0];return Camera(c['target_m'],c['picture_height_m'],y,p,(512,512))
def capture(P,I,c):
 Q=c(P);hit,b,depth=raster(Q,I,c.size,one_sided=False);m=hit>=0;T=P[I];n=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]);n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-30)
 N=np.zeros((*m.shape,3));N[m]=(n@c.axes.T)[hit[m]]
 return {'mask':m,'depth':depth,'normal':N,'clay':clay(P,I,hit,c),'wire':visible_edges(Q,I,depth,c.span*.0006)}
def metric(a,b):
 A=a['mask'];B=b['mask'];both=A&B;ea=A&~binary_erosion(A);eb=B&~binary_erosion(B)
 assert ea.any()and eb.any()
 grad=np.degrees(np.arccos(np.clip((a['normal'][both]*b['normal'][both]).sum(1),-1,1)))
 return {'iou':float(both.sum()/max((A|B).sum(),1)),'boundaryPx':float((distance_transform_edt(~ea)[eb].mean()+distance_transform_edt(~eb)[ea].mean())*.5),'commonPx':int(both.sum()),'nativePx':int(A.sum()),'candidatePx':int(B.sum()),'depthMeanMm':float(abs(a['depth'][both]-b['depth'][both]).mean()*1000)if both.any()else None,'normalMeanDeg':float(grad.mean())if both.any()else None}
def row_bounds(m):
 out={}
 for j in np.flatnonzero(m.any(1)):
  k=np.flatnonzero(m[j]);out[int(j)]=(int(k[0]),int(k[-1])+1,int(1+np.sum(np.diff(k)>1)))
 return out
def measure_rows(a,b):
 A=row_bounds(a);B=row_bounds(b);common=sorted(set(A)&set(B));d=[abs(A[k][j]-B[k][j])for k in common for j in (0,1)]
 return {'sourceRows':len(A),'candidateRows':len(B),'commonRows':len(common),'coverage':len(common)/max(1,len(A)),'intervalEdgeMeanAbsPx':float(np.mean(d))if d else None,'candidateMultirunRows':sum(x[2]>1 for x in B.values())}
def contact(P,I,H,HI,labels,y0,y1):
 Q=P[I];p=H[HI];eligible=((p.max(1)>=Q.min((0,1)))&(p.min(1)<=Q.max((0,1)))).all(1)
 if not eligible.any():return {'strictPairs':0,'offRootStrictPairs':0,'categories':{},'offRootCategories':{}}
 J=np.flatnonzero(eligible);u=np.unique(HI[J]);cross=cross_exact(P.astype(float),I,H[u].astype(float),np.searchsorted(u,HI[J]));l=labels[J[cross[:,1]]]
 # Same observed 15% root-side band based on signed face centroid vertical position.
 t=(Q.mean(1)[:,1]-y0)/(y1-y0);off=t[cross[:,0]]>.15
 return {'strictPairs':len(cross),'offRootStrictPairs':int(off.sum()),'categories':dict(collections.Counter(map(str,l))),'offRootCategories':dict(collections.Counter(map(str,l[off]))),'contextTrianglesAABB':int(eligible.sum())}
def true_section(P,I,y):
 T=P[I];a=[]
 for q in T:
  points=[]
  for i,j in [(0,1),(1,2),(2,0)]:
   x,z=q[i],q[j]
   if (x[1]-y)*(z[1]-y)<0:points.append((x+(z-x)*(y-x[1])/(z[1]-x[1]))[[0,2]])
   elif x[1]==y and z[1]!=y:points.append(x[[0,2]])
  if len(points)==2 and np.linalg.norm(np.asarray(points[1])-points[0])>1e-12:a.append(points)
 return np.asarray(a)
def section_observations(P,I,q,prior):
 def segsamples(x):
  t=np.linspace(0,1,96,endpoint=False)
  return (x[:,None]+t[None,:,None]*(np.roll(x,-1,axis=0)-x)[:,None]).reshape(-1,2)
 axis=0 if prior['widthAxis']=='x' else 1;minor=1-axis;sgn=prior['outwardMinorSign'];lens=np.asarray(prior['normalizedSection']);theta=np.arange(8)*np.pi/4
 rows=[]
 for k,S in enumerate(q['stations']):
  if k in (0,10):continue # extrema proxies not true 3D root/tip markers
  sec=true_section(P,I,S[1])
  if len(sec)==0:continue
  bounds=sec.reshape(-1,2);lo=bounds.min(0);hi=bounds.max(0);cent=(lo+hi)/2;rad=(hi-lo)/2
  err=np.r_[abs(cent-np.array(S)[[0,2]]),abs(rad-np.array(S)[[3,4]])]*1000
  # Postfreeze representation diagnostic: even ideal observed extrema do not establish the actual section's perimeter.
  theta=np.arange(720)*2*np.pi/720;ellipse=cent+rad*np.c_[np.cos(theta),np.sin(theta)]
  t=(np.arange(12)+.5)/12;pts=(sec[:,0,None]+t[None,:,None]*(sec[:,1,None]-sec[:,0,None])).reshape(-1,2)
  d=cKDTree(ellipse).query(pts)[0]*1000
  center0=np.array([S[0],S[2]]);radii=np.maximum(S[3:],.00025)
  polyA=center0+radii*np.c_[np.cos(theta),np.sin(theta)]
  polyB=np.repeat(center0[None],8,axis=0);polyB[:,axis]+=radii[axis]*lens[:,0];polyB[:,minor]+=sgn*radii[minor]*lens[:,1]
  da=cKDTree(segsamples(polyA)).query(pts)[0]*1000;db=cKDTree(segsamples(polyB)).query(pts)[0]*1000
  rows.append({'station':k,'observedVsExactSliceCenterAbsMm':err[:2].tolist(),'observedVsExactSliceHalfwidthAbsMm':err[2:].tolist(),'actualSectionToIdealAxisEllipseMeanMm':float(d.mean()),'actualSectionToIdealAxisEllipseP95Mm':float(np.percentile(d,95)),'actualSectionSegments':len(sec),'actualSectionToObservedEllipse8MeanMm':float(da.mean()),'actualSectionToObservedLens8MeanMm':float(db.mean())})
 return {'rows':rows,'meanCenterObsAbsMm':float(np.mean([r['observedVsExactSliceCenterAbsMm']for r in rows])),'meanHalfwidthObsAbsMm':float(np.mean([r['observedVsExactSliceHalfwidthAbsMm']for r in rows])),'meanSectionToIdealEllipseMm':float(np.mean([r['actualSectionToIdealAxisEllipseMeanMm']for r in rows])),'meanSectionToIdealEllipseP95Mm':float(np.mean([r['actualSectionToIdealAxisEllipseP95Mm']for r in rows]))}
def gates(a,b,g): # "b" candidate vs baseline a
 return {'trueP95Gain10pct':bool(b['trueMeanDirectionalP95Mm']<=.9*a['trueMeanDirectionalP95Mm']),'heldContourNonworse':bool(b['heldBoundaryPx']<=a['heldBoundaryPx']+.25),'heldDepthNonworse':bool(b['heldDepthMeanMm']<=a['heldDepthMeanMm']),'heldNormalNonworse1Deg':bool(b['heldNormalMeanDeg']<=a['heldNormalMeanDeg']+1),'physicalAndContext':bool(g),'absoluteHeldIoU':bool(b['heldIoUMean']>=.9),'absoluteP95Under5PctLength':bool(b['trueDirectionalP95Ratio']<=.05)}
if __name__=='__main__':
 st=time.monotonic();freeze=json.loads((D/'candidate-freeze.json').read_text())
 for p,h in freeze['candidates'].items():assert sha(D/p)==h
 assert sha(D/'fit-receipt.json')==freeze['fitReceiptSHA'];assert sha(D/'observations/observed-controls.json')==freeze['observationSHA']
 fit=json.loads((D/'fit-receipt.json').read_text());obs=json.loads((D/'observations/observed-controls.json').read_text());qual=json.loads((D/'qualification-receipt.json').read_text());ctx=np.load(D/'private-truth/context.npz');assert sha(D/'private-truth/context.npz')==qual['sourceContextSHA'];H,HI,L,M,NI,MN=[ctx[k]for k in ('P','I','labels','H','HI','hostTriangleObject')]
 O=D/'private-held';O.mkdir(mode=0o700,exist_ok=True)
 angles=[(0,0),(90,0),(22.5,0),(-22.5,0),(67.5,0),(-67.5,0),(135,0),(180,0),(35,20),(100,-20)]
 reports={};shown={};context={}
 for q in obs['locks']:
  name=q['name'];mid=q['nativeEdgeID'];srcrow=next(x for x in qual['sourceLockTruth']if x['name']==name);assert sha(D/'private-truth'/f'{name}.npz')==srcrow['privateTruthSha']
  src=np.load(D/'private-truth'/f'{name}.npz');P,I=src['P'],src['I']
  if not q['eligible']:reports[name]={'eligible':False};continue
  y0=q['stations'][0][1];y1=q['stations'][-1][1];length=abs(y1-y0)*1000
  labels=np.asarray(list(L[L!=name])+list(MN));U=np.vstack([H,M]);T=np.vstack([HI[L!=name],NI+len(H)])
  # Correct names: source native nonselected hair labels and nonhair objects separately.
  orig=contact(P,I,U,T,labels,y0,y1);boxes={};arms={}
  sourceSample=sample(P,I,8192)
  for k,ar in fit['arms'][name].items():
   if not ar['valid']:arms[k]={'valid':False,'reason':ar.get('reason')};continue
   dat=np.load(D/'private-candidates'/f'{name}-{k}.npz');p,t=dat['P'],dat['I'];boxes[k]=(p,t)
   c0=closest(sourceSample,p,t)[2]*1000;c1=closest(sample(p,t,8192),P,I)[2]*1000
   contact0=contact(p,t,U,T,labels,y0,y1);geom=ar['geometry'];newCats=sorted(set(contact0['categories'])-set(orig['categories']));newOffCats=sorted(set(contact0['offRootCategories'])-set(orig['offRootCategories']))
   physical=(geom['Euler']==2 and geom['boundary']==geom['sameDirected']==geom['nonmanifold']==geom['degenerate']==geom['strictSelf']==0 and geom['signedVolumeM3']>0 and geom['T']==256 and contact0['offRootStrictPairs']<=orig['offRootStrictPairs'] and not newCats and not newOffCats)
   arms[k]={'valid':True,'trueMeanDirectionalP95Mm':float((np.quantile(c0,.95)+np.quantile(c1,.95))/2),'trueSymmetricRMSMm':float(np.sqrt((np.mean(c0*c0)+np.mean(c1*c1))/2)),'directionalP95Mm':[float(np.quantile(c0,.95)),float(np.quantile(c1,.95))],'contact':contact0,'newContactCategories':newCats,'newOffRootCategories':newOffCats,'physicalContextGate':physical}
   arms[k]['trueDirectionalP95Ratio']=arms[k]['trueMeanDirectionalP95Mm']/length
  rows=[];shown[name]={}
  for y,pitch in angles:
   c=cam(q,y,pitch);s=capture(P,I,c);training=(y,pitch)in angles[:2];lab=f'y{y:+06.1f}_e{pitch:+03d}'
   if training:
    raw=np.array(Image.open(D/'observations'/f'{name}-y{y}-mask.png'))>0;assert np.array_equal(s['mask'],raw)
   else:
    f=O/f'{name}-{lab}-source-mask.png';Image.fromarray(s['mask'].astype('uint8')*255).save(f)
   row={'yaw':y,'pitch':pitch,'train':training,'sourceMaskSHA':None if training else sha(f)}
   display={'Native':s}
   for k,(p,t) in boxes.items():
    r=capture(p,t,c);row[k]=metric(s,r);display[k]=r
    if training:row[k]['observedRowInterval']=measure_rows(s['mask'],r['mask'])
   if (y,pitch) in [(0,0),(90,0),(67.5,0),(135,0)]:shown[name][(y,pitch)]=display
   rows.append(row)
  held=[row for row in rows if not row['train']]
  for k in boxes:
   a=arms[k];a.update({'heldIoUMean':float(np.mean([r[k]['iou'] for r in held])),'heldBoundaryPx':float(np.mean([r[k]['boundaryPx'] for r in held])),'heldDepthMeanMm':float(np.mean([r[k]['depthMeanMm']for r in held])),'heldNormalMeanDeg':float(np.mean([r[k]['normalMeanDeg']for r in held])),'trainMeanIoU':float(np.mean([r[k]['iou']for r in rows if r['train']])),'trainMeanContourPx':float(np.mean([r[k]['boundaryPx']for r in rows if r['train']]))})
  cmp={}
  if 'A' in boxes and 'B' in boxes:cmp['AToB']=gates(arms['A'],arms['B'],arms['B']['physicalContextGate'])
  if 'A' in boxes and 'C' in boxes:
   a,b=arms['A'],arms['C'];cmp['AToC']={'trueP95WithinMax0p5mmOr1PctLength':bool(b['trueMeanDirectionalP95Mm']<=a['trueMeanDirectionalP95Mm']+max(.5,.01*length)),'heldIoUWithin0p02':bool(b['heldIoUMean']>=a['heldIoUMean']-.02),'heldContourWithin1px':bool(b['heldBoundaryPx']<=a['heldBoundaryPx']+1),'heldDepthWithin0p5mm':bool(b['heldDepthMeanMm']<=a['heldDepthMeanMm']+.5),'heldNormalWithin2Deg':bool(b['heldNormalMeanDeg']<=a['heldNormalMeanDeg']+2),'physicalAndContext':bool(b['physicalContextGate']),'absoluteHeldIoU':bool(b['heldIoUMean']>=.9),'absoluteP95Under5PctLength':bool(b['trueDirectionalP95Ratio']<=.05)}
  reports[name]={'eligible':True,'nativeEdgeID':mid,'observedLengthMm':length,'actualNativeContact':orig,'actualSectionObservationDiagnostic':section_observations(P,I,q,fit['arms'][name]['B']['shapePrior']),'arms':arms,'views':rows,'comparisons':cmp}
  print(name,'obs',reports[name]['actualSectionObservationDiagnostic']['meanCenterObsAbsMm'],reports[name]['actualSectionObservationDiagnostic']['meanHalfwidthObsAbsMm'],reports[name]['actualSectionObservationDiagnostic']['meanSectionToIdealEllipseMm'],'native contact',orig,flush=True)
  for k in boxes:print(k,arms[k],flush=True)
  print(cmp,flush=True)
  # Actual unchanged context groom, one isolated target substitution. Camera frame from full native hair bounds only for visual context.
  ht=HI[L!=name];c0=(H.min(0)+H.max(0))/2;span=float(np.ptp(H,axis=0).max()*1.22);c=Camera(c0,span,30 if np.mean(P[:,0])>0 else -30,0,(400,400))
  context[name]={}
  for k,(p,t)in {'Native':(P,I),**boxes}.items():
   Q=np.vstack([H,p]);J=np.vstack([ht,t+len(H)]);hit,b,dd=raster(c(Q),J,c.size,one_sided=False);im=clay(Q,J,hit,c);visible=(hit>=len(ht));im[visible]=(im[visible].astype(float)*np.array([.62,.86,.99])).astype('uint8');context[name][k]=im
 Fnt='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';F=ImageFont.truetype(Fnt,22);sm=ImageFont.truetype(Fnt,14);stages=['Native','A','B','C'];S=240
 def board(path,camera_rows,wire=False):
  L0=[(name,y,p)for name in shown for y,p in camera_rows];im=Image.new('RGB',(S*4,(S+24)*len(L0)+67),'#eeeae2');dr=ImageDraw.Draw(im)
  dr.text((8,3),'Actual Akane front locks | section family and width cost',font=F,fill='#25435a');dr.text((8,32),('True measured front/side | actual visible wire'if wire else 'Independent held cameras | actual geometry clay')+' | same 256T final A/B/C',font=sm,fill='#25435a')
  for i,(name,y,pitch)in enumerate(L0):
   q=shown[name][y,pitch];yy=67+i*(S+24)
   for j,k in enumerate(stages):
    if k not in q:dr.text((j*S+8,yy+10),'INVALID',font=F,fill='#ab3131');continue
    a=q[k]['clay'].copy()
    if wire:a[q[k]['wire']]=[58,75,91]
    im.paste(Image.fromarray(a).resize((S,S)),(j*S,yy));dr.text((j*S+5,yy+S+4),f'{name} {k} {y}°',font=sm,fill='#25435a')
  im.save(D/path,quality=92)
 board('actual-training-wire.jpg',[(0,0),(90,0)],True)
 board('actual-held-clay.jpg',[(67.5,0),(135,0)],False)
 im=Image.new('RGB',(4*S,(S+24)*len(context)+60),'#eeeae2');dr=ImageDraw.Draw(im);dr.text((8,3),'Actual retained native hair context | one selected lock at a time',font=F,fill='#25435a');dr.text((8,32),'Blue tint identifies selected visible surface only. Unchanged other geometry; source/candidate overlap still measured separately.',font=sm,fill='#25435a')
 for i,(name,q)in enumerate(context.items()):
  yy=60+i*(S+24)
  for j,k in enumerate(stages):
   if k not in q:continue
   im.paste(Image.fromarray(q[k]).resize((S,S)),(j*S,yy));dr.text((j*S+4,yy+S+4),f'{name} {k}',font=sm,fill='#25435a')
 im.save(D/'actual-retained-groom.jpg',quality=92)
 res={'elapsedEvaluationSeconds':time.monotonic()-st,'newHeldCameras':angles[2:],'trainCameras':angles[:2],'truthSourceSHA':qual['exactOriginalSourceSHA'],'frozenCandidatesSHA':sha(D/'candidate-freeze.json'),'perLock':reports,'boards':{k:sha(D/k)for k in ['actual-training-wire.jpg','actual-held-clay.jpg','actual-retained-groom.jpg','actual-two-view-observations.jpg']},'scope':'actual isolated source and independently captured known-identity held; contact count tessellation dependent; no source shape/UV/material transfer; root classification by actual triangle centroid in first15% of observed signed y range'}
 (D/'evaluation-receipt.json').write_text(json.dumps(res,indent=2,default=lambda x:x.item())+'\n')
