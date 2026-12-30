"""New-view actual geometry evaluation. Read the protected historical source native
array only after verifying completed candidate freeze. No fit, no refit."""
import sys,json,time,resource,hashlib,os,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
R=Path(__file__).resolve().parent;E=R.parent/'e27';sys.path.insert(0,str(E))
from evaluator import glb,combine,section,audit,Camera,raster,clay,mask_iou,pct,sha
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
t=time.monotonic();fr=json.loads((R/'candidate-freeze.json').read_text());assert all(sha(R/'candidate'/k)==v for k,v in fr['files'].items())
m=json.loads((R/'measurement.json').read_text());sol=json.loads((R/'solution.json').read_text());g=m['gauge'];T=np.array(g['target_m']);S=g['pixelsPerM'];W=g['Wpx'];H=g['Hpx'];oy=g['oy'];ox=g['ox'];sf=g['factor'];off=np.array(g['offset_m'])
# The only native source P/F access in e29, after candidate freeze.
assert sha(E/'held/evaluator-private.npz')=='45a21a5b9725fb4c8cb62a972885abe649b7a7638c7e192eecb29cd8e248cfcb'
v=np.load(E/'held/evaluator-private.npz',allow_pickle=False);SP,SF,SO=v['P'],v['F'],v['owner'];assert len(SF)==9854
def get(where,stem):
 p,morph,asset=glb(where/(stem+'.glb'),where/(stem+'.obj'))
 p=[{**q,'P':q['P']*sf+off}for q in p]
 P,F,I=combine(p);names=[q['name']for q in p]
 return {'parts':p,'P':P,'F':F,'ids':I,'names':names,'skin':F[I==names.index('Surface')]}
A=get(E/'candidate','Fit');B=get(R/'candidate','Fit')
topology={'partsA':len(A['parts']),'partsB':len(B['parts']),'sameNames':A['names']==B['names'],'sameNativeIndices':all(np.array_equal(a['F'],b['F'])for a,b in zip(A['parts'],B['parts'])),'trianglesA':len(A['F']),'trianglesB':len(B['F'])}
def trainvalue(M,row):
 P,F=M['P'],M['skin'];C=Camera(T,g['span'],row['view'],0,(480,480))
 if row['mode']=='top':return float(C(P[np.unique(F)])[:,1].min())
 Q=section(P,F,T[1]+(240-row['row']-.5)/S);assert len(Q);z=C(Q)[:,0]
 return float({'halfWidth':(z.max()-z.min())/2,'frontDepth':z.min(),'rearCut':z.max()}[row['mode']])
rows=[]
for r in m['rows']:
 a=trainvalue(A,r);b=trainvalue(B,r);assert abs(a-r['baselinePx'])<1e-6
 rows.append({**r,'actualRefinedPx':b,'signedRefinedMinusObservedPx':b-r['observedPx']})
groups={}
for k in dict.fromkeys(q['group']for q in rows):
 rr=[q for q in rows if q['group']==k];aa=np.array([q['baselinePx']-q['observedPx']for q in rr]);bb=np.array([q['actualRefinedPx']-q['observedPx']for q in rr])
 groups[k]={'baseline':pct(aa),'refined':pct(bb),'improvement':float(1-np.sqrt(np.mean(bb*bb))/np.sqrt(np.mean(aa*aa)))}
anatomy=['upperWidth','lowerWidth','upperFore','lowerProfile'];ta=float(np.sqrt(np.mean([groups[k]['baseline']['rms']**2 for k in anatomy])));tb=float(np.sqrt(np.mean([groups[k]['refined']['rms']**2 for k in anatomy])))
def contour(P,F,C,ys,edge):
 q=[]
 for y in ys:
  Q=section(P,F,T[1]+(240-y-.5)/S);x=C(Q)[:,0]if len(Q)else []
  q.append(float((min if edge=='left'else max)(x)) if len(x)else None)
 return q
sfskin=SF[SO==0];roi_face=np.isin(SO,[0,12,13,26,28]);Y,X=np.indices((480,480));lower_band=(Y>=oy)&(Y<=oy+H+2)
zroi=(Y>=oy-.12*H)&(Y<=oy+.88*H)&(abs(X+.5-ox)<=.58*W)
def rendered(M,C):
 P,F,I,names=M['P'],M['F'],M['ids'],M['names'];coords=C(P);hi,_,dep=raster(coords,F,(480,480));owner=np.full(hi.shape,-1,int);owner[hi>=0]=I[hi[hi>=0]]
 iids=[i for i,n in enumerate(names)if n.startswith(('Iris','Pupil','Catchlight'))];iris=np.isin(owner,iids)
 fids=[i for i,n in enumerate(names)if n=='Surface'or n.startswith(('Sclera','Iris','Pupil','Catchlight'))]
 h=raster(coords,F[np.isin(I,fids)],(480,480))[0]
 return {'image':Image.fromarray(clay(P,F,hi,C)),'mask':h>=0,'owner':owner,'dep':dep,'iris':iris,'skin':owner==names.index('Surface'),'ap':np.isin(owner,[i for i,n in enumerate(names)if n.startswith(('Sclera','Iris','Pupil','Catchlight'))])&(X>=240)}
result=[];pics=[]
for yaw in [0,90,-15,15,-45,45,-75,75]:
 C=Camera(T,g['span'],yaw,0,(480,480));coords=C(SP);sh,_,sd=raster(coords,SF,(480,480));own=np.full(sh.shape,-1,int);own[sh>=0]=SO[sh[sh>=0]]
 ss=raster(coords,SF[roi_face],(480,480))[0]>=0
 pa=rendered(A,C);pb=rendered(B,C);srcI=np.isin(own,[12,13,26,28]);src=(own==0)&zroi
 info={'yaw':yaw,'isTrain':yaw in [0,90]}
 groupss={}
 for name,f0,f1 in [('jaw',.50,.85),('chin',.86,.97)]:
  ys=np.arange(int(np.ceil(oy+f0*H)),int(np.floor(oy+f1*H))+1,3)
  for edge in (['left','right']if abs(yaw)<=15 else ['left'if yaw>0 else 'right']):
   x=contour(SP,sfskin,C,ys,edge);a=contour(A['P'],A['skin'],C,ys,edge);b=contour(B['P'],B['skin'],C,ys,edge)
   ok=[i for i in range(len(x))if x[i]is not None and a[i]is not None and b[i]is not None]
   aa=np.array([a[i]-x[i]for i in ok]);bb=np.array([b[i]-x[i]for i in ok])
   groupss[name+'.'+edge]={'rows':len(ys),'common':len(ok),'baseline':pct(aa),'refined':pct(bb)}
 info['newHeldLowerFacialSection']=groupss
 for k,M in [('baseline',pa),('refined',pb)]:
  common=src&M['skin'];d=(M['dep'][common]-sd[common])*1000
  z={'coverage':float(common.sum()/max(1,src.sum())),'errorMM':pct(d)}
  z['irisOwnerIoU']=mask_iou(srcI,M['iris']);z['lowerBandIoU']=mask_iou(ss&lower_band,M['mask']&lower_band)
  if yaw==0:z['frontRightApertureIoU']=mask_iou(np.asarray(Image.open(E/'train/0-aperture-observed.png'))>0,M['ap'])
  info[k]=z
 result.append(info)
 def overlay(x):
  d=np.full((*ss.shape,3),255,np.uint8);d[ss&x]=[203,203,203];d[ss&~x]=[227,68,66];d[~ss&x]=[76,130,226];return Image.fromarray(d)
 pics.append((yaw,Image.fromarray(clay(SP,SF,sh,C)),pa['image'],pb['image'],overlay(pa['mask']),overlay(pb['mask'])))
held=[v for v in result if not v['isTrain']]
old=[];new=[];local=[]
for v in held:
 ra=[r['baseline']['rms']for r in v['newHeldLowerFacialSection'].values()if r['baseline']];rb=[r['refined']['rms']for r in v['newHeldLowerFacialSection'].values()if r['refined']]
 a=float(np.sqrt(np.mean(np.array(ra)**2)));b=float(np.sqrt(np.mean(np.array(rb)**2)));old.append(a);new.append(b);local.append({'yaw':v['yaw'],'baselineRMS':a,'refinedRMS':b})
ha=float(np.mean(old));hb=float(np.mean(new))
da=float(np.mean([v['baseline']['errorMM']['p95Abs']for v in held]));db=float(np.mean([v['refined']['errorMM']['p95Abs']for v in held]))
gates={'actualFrontAnatomicalRMSGain10pct':tb<=.9*ta,'actualLowerFrontalWidthRMSLE2':groups['lowerWidth']['refined']['rms']<=2,'actualFrontApertureIoUGE80':result[0]['refined']['frontRightApertureIoU']>=.8,'newHeldLowerJawChinGain10pctAnd1pxNoPerViewRegression1px':hb<=.9*ha and ha-hb>=1 and max(np.array(new)-old)<=1,'newHeldCentralDepthP95Gain10pctNoPerViewRegression0p5mmCoverage2pp':db<=.9*da and all(v['refined']['errorMM']['p95Abs']-v['baseline']['errorMM']['p95Abs']<=.5 and v['refined']['coverage']>=v['baseline']['coverage']-.02 for v in held),'absoluteNewHeldDepthP95LE4mmCoverageGE90pct':all(v['refined']['errorMM']['p95Abs']<=4 and v['refined']['coverage']>=.9 for v in held)}
d={'scope':'One actual CC0 source, prefit training only. New unused native projections; source partial face-mask domain not complete skull. All geometry source held P/F used AFTER new candidate freeze. Original e27 unchanged. New followup is local refinement not fine-tuned held, no production acceptance.','originalGLBSHA':sha(E/'candidate/Fit.glb'),'newGLBSHA':sha(R/'candidate/Fit.glb'),'normalizedSourceMeasurementTable':m['semanticMeasurements'],'changedParameters':sol['selected'],'trainingRows':rows,'trainingGroups':groups,'anatomicalRegionMacroRMS':{'baseline':ta,'refined':tb,'gain':1-tb/ta},'newHeldJawChinMacroRMS':{'baseline':ha,'refined':hb,'gain':1-hb/ha,'perView':local},'newHeldCommonDepthP95MacroMM':{'baseline':da,'refined':db,'gain':1-db/da},'views':result,'topologyNeutral':topology,'gates':gates,'wallSec':time.monotonic()-t}
(R/'evaluation.json').write_text(json.dumps(d,indent=2,allow_nan=False,default=lambda o:o.item() if isinstance(o,np.generic) else (_ for _ in ()).throw(TypeError(type(o).__name__))))
w=185;h=204;board=Image.new('RGB',(w*8,h*4+52),'white');dr=ImageDraw.Draw(board)
dr.text((5,4),'Q2/e29 | actual source measurements -> bounded Face Lab controls | same camera/gauge | new held ±15/45/75',fill='black')
for i,(yaw,Z,Ai,Bi,O1,O2) in enumerate(pics):
 for k,img in enumerate([Z,Ai,Bi]):
  board.paste(img.resize((w,w),Image.Resampling.LANCZOS),(i*w,k*h+22))
  dr.text((i*w+3,(k+1)*h+3),f'{yaw:+}° '+['real source','before e27','measured adjustment'][k],fill='black')
 for j,O in enumerate([O1,O2]):
  board.paste(O.resize((w//2,w//2),Image.Resampling.LANCZOS),(i*w+j*w//2,3*h+22))
 dr.text((i*w+3,3*h+123),'old / new outline diff',fill='black')
dr.text((5,4*h+14),'Red source only; blue fit only. Upper source cutout mismatched intentional mask domain; profile rear edge is not full skull truth.',fill='black')
dr.text((5,4*h+29),'Sick source: MITUBASINA CC0. Adapted Face Lab: toyxyz CC BY 4.0. Clay native actual exports; no source rig motion.',fill='black')
board.save(R/'board.jpg',quality=90)
print(json.dumps({'training':{k:{'A':v['baseline']['rms'],'B':v['refined']['rms']}for k,v in groups.items()},'anatomic':d['anatomicalRegionMacroRMS'],'heldLower':d['newHeldJawChinMacroRMS'],'heldDepth':d['newHeldCommonDepthP95MacroMM'],'gates':gates,'topology':topology,'time':time.monotonic()-t,'peakRSSKiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},indent=2,default=lambda o:o.item() if isinstance(o,np.generic) else (_ for _ in ()).throw(TypeError(type(o).__name__))))

