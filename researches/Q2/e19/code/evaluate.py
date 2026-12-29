"""Post-freeze actual native target geometry; no fitter or candidate mutation."""
import os
from pathlib import Path
import sys,json,hashlib,time,ast,collections
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import binary_erosion,distance_transform_edt
D=Path(__file__).parent;R=Path(os.environ['ANIMAKE_REPO']);sys.path[:0]=[os.environ['ANIMAKE_DONOR_HELPERS'],str(R/'base/qa')]
from donor_probe import raw_zip,mesh_data
from render_views import Camera,raster,clay,visible_edges
from strict_crossing_gate import exact,mesh
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
s=ast.parse(Path(os.environ['ANIMAKE_EAR_EVAL_SOURCE']).read_text());need={'closest','areas','stats'}
exec(compile(ast.Module(body=[x for x in s.body if isinstance(x,ast.FunctionDef)and x.name in need],type_ignores=[]),'actual_surface_metric','exec'))
def normal(P,T):
 n=np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]]);a=np.linalg.norm(n,axis=1);return n/np.maximum(a[:,None],1e-30),a
def capture(P,T,c,roi):
 Q=c(P);hit,b,d=raster(Q,T,c.size,one_sided=False);m=hit>=0;n,a=normal(P,T);N=np.zeros((*m.shape,3));N[m]=n[hit[m]]
 v=np.zeros((*m.shape,3));v[m]=np.einsum('ni,nij->nj',b[m],P[T[hit[m]]])
 reg=m&(v[:,:,0]>roi[0])&(v[:,:,0]<roi[1])&(v[:,:,1]>roi[2])&(v[:,:,1]<roi[3])&(N[:,:,2]>.25)
 return {'hit':hit,'allmask':m,'mask':reg,'depth':d,'world':v,'normal':N,'clay':clay(P,T,hit,c),'wire':visible_edges(Q,T,d,c.span*.0006)}
def comp(a,b,fixed):
 m=a['mask']&b['mask'];u=a['mask']|b['mask'];assert m.any()and fixed.any()
 def data(z):
  d=abs(a['depth'][z]-b['depth'][z])*1000;n=np.degrees(np.arccos(np.clip((a['normal'][z]*b['normal'][z]).sum(1),-1,1)))
  return {'px':int(z.sum()),'depthMeanMm':float(d.mean()),'depthP95Mm':float(np.quantile(d,.95)),'normalMeanDeg':float(n.mean()),'normalP95Deg':float(np.quantile(n,.95))}
 return {'roiIoU':float(m.sum()/max(1,u.sum())),'targetCoverage':float(m.sum()/max(1,a['mask'].sum())),'actualSourceRegionPx':int(a['mask'].sum()),'candidateRegionPx':int(b['mask'].sum()),'pairCommon':data(m),'allArmCommon':data(fixed)}
def state_test(seed,cand,I,active):
 h=exact(seed.astype(float),I,np.ones(len(I),bool));k=exact(cand.astype(float),I,np.ones(len(I),bool));h0=set(map(tuple,h));k0=set(map(tuple,k));inc=active[I].any(1)
 new=np.asarray(sorted(k0-h0),int).reshape(-1,2);newLocal=int(np.sum(inc[new].any(1)))if len(new)else 0
 n0,a0=normal(seed,I);n1,a1=normal(cand,I);newdeg=int(np.sum(inc&(a0>=1e-12)&(a1<1e-12)));flip=int(np.sum(inc&(a0>=1e-12)&(a1>=1e-12)&((n0*n1).sum(1)<=0)))
 return {'originalGlobalPairs':len(h),'candidateGlobalPairs':len(k),'newGlobalPairs':len(new),'newLocalPairs':newLocal,'oldLocalPairs':int(inc[h].any(1).sum())if len(h)else 0,'candidateLocalPairs':int(inc[k].any(1).sum())if len(k)else 0,'newActiveDegenerate':newdeg,'newActiveOrientationFlip':flip,'originalGlobalDegenerate':int(np.sum(a0<1e-12)),'candidateGlobalDegenerate':int(np.sum(a1<1e-12)),'physicalGate':bool(newLocal==0 and newdeg==0 and flip==0)}
def profile(P,I,c,supports):
 h,_,_=raster(c(P),I,c.size,one_sided=False);m=h>=0;rows=[]
 for a in supports:
  if not a['eligible']:continue
  x=np.flatnonzero(m[a['pixelRow']]);obs=a['sourceObservedForwardZ'];pred=None if len(x)==0 else float(c.target[2]-(x[0]-256)*c.span/512)
  rows.append({'row':a['pixelRow'],'sourceObservedZ':obs,'candidateForwardZ':pred,'absoluteErrorMm':None if pred is None else abs(obs-pred)*1000})
 valid=[q['absoluteErrorMm']for q in rows if q['absoluteErrorMm'] is not None]
 return {'rows':rows,'meanAbsObservedSupportErrorMm':float(np.mean(valid))if valid else None}
def crop_board(q,views,arms,path,title,sub,wire=False):
 S=245;Fnt='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';F=ImageFont.truetype(Fnt,20);sm=ImageFont.truetype(Fnt,13);im=Image.new('RGB',(S*len(arms),(S+25)*len(views)+60),'#eeeae2');d=ImageDraw.Draw(im);d.text((7,3),title,font=F,fill='#25435a');d.text((7,30),sub,font=sm,fill='#25435a')
 for j,v in enumerate(views):
  rows=q[v];union=np.logical_or.reduce([rows[k]['mask']for k in arms]);yy,xx=np.nonzero(union);pad=20;box=(max(0,int(xx.min())-pad),max(0,int(yy.min())-pad),min(512,int(xx.max())+pad+1),min(512,int(yy.max())+pad+1))
  for i,k in enumerate(arms):
   a=rows[k]['clay'].copy()
   if wire:a[rows[k]['wire']]=[58,75,91]
   g=Image.fromarray(a).crop(box);g.thumbnail((S,S));tile=Image.new('RGB',(S,S),'#f8f8f8');tile.paste(g,((S-g.width)//2,(S-g.height)//2));x=i*S;y=60+j*(S+25);im.paste(tile,(x,y));d.text((x+4,y+S+3),f'{k} {v[0]}°/{v[1]}°',font=sm,fill='#25435a')
 im.save(path,quality=93)
if __name__=='__main__':
 st=time.monotonic();S=D/'solver-repair';fr=json.loads((S/'candidate-freeze.json').read_text());assert fr['bothFitSuccess']
 for k,h in fr['candidates'].items():assert sha(S/'private-candidates'/f'{k}.npz')==h
 obs=json.loads((D/'observations/registration-and-observations.json').read_text());qual=json.loads((D/'qualification-receipt.json').read_text());z=np.load(D/'private-donor/registered-donor.npz');P,I,active,u=[z[k]for k in ('P','I','active','nativeIndices')];arms={'Seed':P}
 for k in ('A','B'):
  a=np.load(S/'private-candidates'/f'{k}.npz');assert np.array_equal(a['I'],I)and np.array_equal(a['P'][~active],P[~active]);arms[k]=a['P']
 target=D/'private-target/target-native-skin.npz';assert sha(target)==qual['privateTargetTruthSHA'];truth=np.load(target);Q,J=truth['P'],truth['I'];roi=obs['roiXYM'];c0=obs['commonCamera']
 native=json.loads((D/'native-export-receipt.json').read_text())
 for k in ('A','B'):
  p=D/'private-native-output'/f'{k}-registered-local.glb';assert sha(p)==native['arms'][k]['standardDiagnosticGLBSHA'];_,v,t,_=mesh(p,'Donor_main_skin',0);assert np.array_equal(v,arms[k].astype('f4').astype(float))and np.array_equal(t,I)
 # Verify actual original rig source preserved and check three real native sampled states.
 raw=raw_zip('Sick_v1.1.zip','Sick.fbx');assert hashlib.sha256(raw).hexdigest()==native['originalNativeSHA'];g=mesh_data(raw)['Body'];sc=np.array(obs['registeredDonorAffineScale'])
 deltas={'Rest':np.zeros_like(P),'BilateralBlink':(g['shapes']['Eye_Blink_L'][u]+g['shapes']['Eye_Blink_R'][u])*sc,'MouthA':g['shapes']['Mouth_A'][u]*sc}
 states={}
 for name,d in deltas.items():
  states[name]={k:state_test(P+d,arms[k]+d,I,active)for k in ('A','B')};print('Actual state',name,states[name],flush=True)
 # All data below actual target evaluator, no parameter fitting.
 C=[(0,0),(30,0),(-30,0),(60,0),(-60,0),(15,20),(-15,20),(35,-15),(-35,-15)]
 O=D/'private-held';O.mkdir(mode=0o700,exist_ok=True);rows=[];shown={};front=None
 for y,p in C:
  c=Camera(c0['target_m'],c0['picture_height_m'],y,p,(512,512));a=capture(Q,J,c,roi);b={k:capture(v,I,c,roi)for k,v in arms.items()};common=a['mask']&b['Seed']['mask']&b['A']['mask']&b['B']['mask']
  assert common.any()
  row={'yaw':y,'pitch':p,'actualSharedCommonPx':int(common.sum()),'targetRegionPx':int(a['mask'].sum()),'sharedCoverage':float(common.sum()/a['mask'].sum()),'arms':{k:comp(a,v,common)for k,v in b.items()}}
  lab=f'y{y:+03d}_e{p:+03d}';q0=O/f'{lab}-sourceROIMask.png';Image.fromarray(a['mask'].astype('uint8')*255).save(q0);row['actualSourceROIMaskSHA']=sha(q0)
  rows.append(row);shown[(y,p)]={'NativeTarget':a,**b}
  if y==p==0:front=(a,b,common)
  print('view',y,p,row['actualSharedCommonPx'],[(k,round(v['allArmCommon']['depthMeanMm'],3),round(v['roiIoU'],3))for k,v in row['arms'].items()],flush=True)
 source,b,common=front;idx=np.flatnonzero(common);sid=idx[np.linspace(0,len(idx)-1,min(8192,len(idx)),dtype=int)];srcPoints=source['world'].reshape(-1,3)[sid]
 sourceT=J[np.unique(source['hit'][source['mask']])];samples={}
 for k,v in b.items():
  ca=v['world'].reshape(-1,3)[sid];T=I[np.unique(v['hit'][v['mask']])];d0=closest(srcPoints,arms[k],T)[2]*1000;d1=closest(ca,Q,sourceT)[2]*1000
  samples[k]={'actualSamplesEach':len(sid),'sourceLocalParentFacets':len(sourceT),'candidateLocalParentFacets':len(T),'directionalP95Mm':[float(np.quantile(d0,.95)),float(np.quantile(d1,.95))],'meanDirectionalP95Mm':float((np.quantile(d0,.95)+np.quantile(d1,.95))/2),'symmetricRMSMm':float(np.sqrt((np.mean(d0*d0)+np.mean(d1*d1))/2))}
 cp=Camera(c0['target_m'],c0['picture_height_m'],90,0,(512,512));supports=obs['profileSupportObservations'];profiles={k:profile(v,I,cp,supports)for k,v in arms.items()}
 agg={}
 for k in arms:
  v=[r['arms'][k]for r in rows[1:]]
  agg[k]={'frontGraph':rows[0]['arms'][k]['allArmCommon'],'frontROIIoU':rows[0]['arms'][k]['roiIoU'],'heldMeanDepthMm':float(np.mean([z['allArmCommon']['depthMeanMm']for z in v])),'heldMeanNormalDeg':float(np.mean([z['allArmCommon']['normalMeanDeg']for z in v])),'heldPairMeanDepthMm':float(np.mean([z['pairCommon']['depthMeanMm']for z in v])),'heldPairMeanNormalDeg':float(np.mean([z['pairCommon']['normalMeanDeg']for z in v])),'heldMeanROIIoU':float(np.mean([z['roiIoU']for z in v])),'heldMeanTargetCoverage':float(np.mean([z['targetCoverage']for z in v])),'trueSampledRegionP95Mm':samples[k]['meanDirectionalP95Mm'],'trueSampledRegionRMSMm':samples[k]['symmetricRMSMm'],'observedProfileMeanAbsMm':profiles[k]['meanAbsObservedSupportErrorMm']}
  if k in ('A','B'):agg[k]['physicalMorphGate']=all(q[k]['physicalGate']for q in states.values())
 def gates(x,y):
  return {'heldDepthGain10pct':y['heldMeanDepthMm']<=.9*x['heldMeanDepthMm'],'frontGraphP95Nonworse':y['frontGraph']['depthP95Mm']<=x['frontGraph']['depthP95Mm'],'heldNormalWithin1deg':y['heldMeanNormalDeg']<=x['heldMeanNormalDeg']+1,'trueSampledP95Within0p5mm':y['trueSampledRegionP95Mm']<=x['trueSampledRegionP95Mm']+.5,'heldROIandCoverageWithin0p02':y['heldMeanROIIoU']>=x['heldMeanROIIoU']-.02 and y['heldMeanTargetCoverage']>=x['heldMeanTargetCoverage']-.02,'physicalMorph':y['physicalMorphGate']}
 a,b,g=agg['A'],agg['B'],agg['Seed'];seedGain={k:agg[k]['heldMeanDepthMm']<=.9*g['heldMeanDepthMm']for k in ('A','B')}
 compact={'frontGraphP95Within0p5mm':b['frontGraph']['depthP95Mm']<=a['frontGraph']['depthP95Mm']+.5,'heldDepthWithin0p5mm':b['heldMeanDepthMm']<=a['heldMeanDepthMm']+.5,'heldNormalWithin1deg':b['heldMeanNormalDeg']<=a['heldMeanNormalDeg']+1,'trueSampledP95Within0p5mm':b['trueSampledRegionP95Mm']<=a['trueSampledRegionP95Mm']+.5,'heldROIandCoverageWithin0p02':b['heldMeanROIIoU']>=a['heldMeanROIIoU']-.02 and b['heldMeanTargetCoverage']>=a['heldMeanTargetCoverage']-.02,'physicalMorph':b['physicalMorphGate'],'fewerControls9vs151':True}
 print('aggregate',agg,'comparison',gates(a,b),compact,'seed gain',seedGain,flush=True)
 crop_board(shown,[(0,0),(30,0),(-30,0),(60,0)],['NativeTarget','Seed','A','B'],D/'actual-held-region-clay.jpg','Actual anterior target region | registered seed / direct / semantic','Only common local ROI framing. Real native Akane target vs different Sick donor-based shape.',False)
 crop_board(shown,[(0,0),(30,0),(-30,0)],['NativeTarget','Seed','A','B'],D/'actual-front-oblique-wire.jpg','Actual skin wire | same Sick donor topology A and B','Native target has different actual topology. No whole cranium or eye re-modeling.',True)
 # Actual donor morph source states, same ROI crop, not target expression fitting.
 show={}
 for j,(name,d)in enumerate(deltas.items()):
  c=Camera(c0['target_m'],c0['picture_height_m'],30,0,(512,512));show[(name,0)]={k:capture(v+d,I,c,roi)for k,v in arms.items()}
 crop_board(show,list(show),['Seed','A','B'],D/'actual-donor-native-morph-clay.jpg','Actual preserved native donor expression endpoints | local region','Rest, bilateral source blink, source Mouth_A; native deltas identical, only rest local depth changed.',False)
 result={'elapsedEvaluationSec':time.monotonic()-st,'lockedSourceTrueTargetSHA':sha(target),'finalCandidateFreezeSHA':sha(S/'candidate-freeze.json'),'heldCameras':C[1:],'sourceTargetNativeGeometryScope':'local visible facial region only; no full head or target rig claim','aggregates':agg,'geometrySamples':samples,'observedProfileSupport':profiles,'views':rows,'actualSourceDonorMorphStates':states,'superiorityGatesBvsA':gates(a,b),'compactNoninferiorityBvsA':compact,'initialSeedGain10pct':seedGain,'boards':{q:sha(D/q)for q in ['actual-held-region-clay.jpg','actual-front-oblique-wire.jpg','actual-donor-native-morph-clay.jpg','actual-observation-qualification.jpg']}}
 (D/'evaluation-receipt.json').write_text(json.dumps(result,indent=2,default=lambda x:x.item())+'\n')
