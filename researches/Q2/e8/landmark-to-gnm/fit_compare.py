"""Actual HRNet observations -> same original GNM neutral base C96 fit.
Manual arm is earlier exact C96 artifact. No hidden held targets in fitting.
Use original fit functions, cameras, ridge/bounds/sto p and actual full model.
"""
import argparse,ast,json,hashlib,sys,time,resource,platform
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.optimize import least_squares,lsq_linear
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from gnm.shape import gnm_numpy,gnm_landmarks
P=Path(__file__).resolve().parent
ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['fit','evaluate']);ap.add_argument('--original',type=Path,required=True);ap.add_argument('--sensitivity',type=Path,required=True);ap.add_argument('--strict-gate',type=Path,required=True);a=ap.parse_args()
ROOT=a.original;SENS=a.sensitivity;GATE=a.strict_gate
def sh(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def dump(p,obj):p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def mae(a,b):return float(np.linalg.norm(np.asarray(a)-np.asarray(b),axis=1).mean())
protocol=json.loads((P/'protocol.json').read_text());cfg=json.loads((ROOT/'config.json').read_text());pf=json.loads((P/'hrnet-train-private.json').read_text());assert pf['protocolSha256']==sh(P/'protocol.json') and sh(ROOT/'config.json')==protocol['originalConfigSha256']and sh(Path(__file__))==protocol['fitScriptSha256']
assert sh(SENS/'freeze.json')==protocol['priorSensitivityFreezeSha256']and sh(SENS/'evaluation/result.json')==protocol['priorSensitivityResultSha256']and sh(GATE)==protocol['strictGateSha256']
assert sh(ROOT/'run.py')==protocol['originalGNMCodeSha256']and sh(SENS/'run_sensitivity.py')==protocol['priorSensitivityCodeSha256'] and sh(ROOT/'weights/gnm_head.npz')==cfg['model_sha256']
t=time.perf_counter();model=gnm_numpy.GNM.from_custom_file(ROOT/'weights/gnm_head.npz');load=time.perf_counter()-t;lmtype=gnm_landmarks.GNMLandmarksType.HEAD_SPARSE_68;V,S=model.vertices_and_landmarks(lmtype);T=np.array(model.triangles,dtype=np.int32)
src=(ROOT/'run.py').read_text()
exec(compile(src[src.index('landcfg=gnm_landmarks'):src.index('# Three preselected semantic controls')],str(ROOT/'run.py'),'exec'),globals())
for f in ast.parse(src).body:
 if isinstance(f,ast.FunctionDef)and f.name in ('camera_rotate','proj','shape','selected','cam_bounds','camera','eval_row','render'):
  exec(compile(ast.Module(body=[f],type_ignores=[]),str(ROOT/'run.py'),'exec'),globals())
# Exactly prior C96 neutral numerical routine, no modification to camera or
# coefficient cap/regularizer. New targets only, same initial cameras.
ss=(SENS/'run_sensitivity.py').read_text()
f=next(f for f in ast.parse(ss).body if isinstance(f,ast.FunctionDef)and f.name=='fit_only')
exec(compile(ast.Module(body=[f],type_ignores=[]),str(SENS/'run_sensitivity.py'),'exec'),globals())
roles=('pilot','manju','willow')
manualSpec=json.loads((SENS/'freeze.json').read_text())
for role in roles:
 assert sh(SENS/'fit'/f'{role}-C96.npz')==manualSpec['files'][f'fit/{role}-C96.npz']
 if role not in ('pilot','manju','willow'):raise AssertionError
pred={(r['role'],r['frame']):r for r in pf['rows']}
assert set(pred)==set((r['role'],r['frame'])for r in protocol['trainingRoster'])
if a.stage=='fit':
 out=P/'fit';out.mkdir(exist_ok=False);result={}
 for role in roles:
  fit=[r for r in cfg['roster']if r['role']==role and r['split']=='fit'];assert len(fit)==2
  new=[]
  for r in fit:
   v=pred[(role,r['frame'])];assert v['sourcePngSha256']==r['sha256']and list(v['semanticPoints'])==list(r['points'])
   q=dict(r);q['points']=v['semanticPoints'];new.append(q)
  info,coef,vertex,cams,actual,cd=fit_only(new,3.,96)
  assert info['bound']==3 and info['maxIterations']==96 and np.max(abs(cd))<=3+1e-6
  d=np.load(SENS/'fit'/f'{role}-C96.npz');vv,sv=model.vertices_and_landmarks(lmtype,identity=d['coef']);assert np.array_equal(vv,d['vertices'])
  pg=np.array([np.mean(sv[inds],axis=0)for inds in cfg['points'].values()]);assert np.array_equal((pg-O)*axis/H,d['actualLandmarks'])
  np.savez_compressed(out/f'{role}-HRNet.npz',coef=coef,coeffDouble=cd,vertices=vertex,trainingCameras=np.asarray(cams),actualLandmarks=actual)
  result[role]={'hrnet':info,'manualExactExistingOfficialPAndSparse':True,'manualExistingCandidateSha256':sh(SENS/'fit'/f'{role}-C96.npz'),'hrnetCandidateCoeffSHA256':digest(coef),'hrnetCandidateVSHA256':digest(vertex),'hrnetTrainingAgainstManualNotObjective':[eval_row(r,actual,c,False)for r,c in zip(fit,cams)],'manualTrainingAgainstManual':[eval_row(r,d['actualLandmarks'],c,False)for r,c in zip(fit,d['trainingCameras'])]}
  print(role,'iter',info['iterations'],'at bound',info['identityAtBoundCount'],'last',info['lastCoefficientDelta'],'actual train HRNet target objective',info['finalObjective'],'actual train/manual', [v['maePx']for v in result[role]['hrnetTrainingAgainstManualNotObjective']],flush=True)
 dump(out/'training-results.json',{'scope':'Same exact original C96 bound/fit and camera registration algorithm, replacement actual HRNet observations only; prior manual C96 candidate exact re-forward. No held evaluated.','privatePredictionSha256':sh(P/'hrnet-train-private.json'),'modelColdLoadSeconds':load,'topologySha256':digest(T),'roles':result})
 files={str(f.relative_to(P)):sh(f)for f in sorted(out.iterdir())}
 for k in ('protocol.json','extract_train.py','fit_compare.py','hrnet-train-private.json'):files[k]=sh(P/k)
 dump(P/'freeze.json',{'files':files,'originalManualSensitivityFreezeSha256':sh(SENS/'freeze.json'),'preHeldEpoch':time.time()})
 print('jointFreeze',sh(P/'freeze.json'));sys.exit(0)
# Fixed candidate and manual C96, only after freeze. Held original manual
# landmarks untouched. Independently registered camera using manual held
# anchors only as previous; withheld residual same original metric.
fr=json.loads((P/'freeze.json').read_text());assert all(sh(P/f)==s for f,s in fr['files'].items());assert not(P/'evaluation').exists()
out=P/'evaluation';out.mkdir();train=json.loads((P/'fit/training-results.json').read_text());manualEval=json.loads((SENS/'evaluation/result.json').read_text());manualClass=json.loads((SENS/'component-classification.json').read_text())
# Exact canonical strict calculation. Full raw GNM has existing anatomy
# intersects; separately quantify true official exterior skin self-pairs.
for f in ast.parse(GATE.read_text()).body:
 if isinstance(f,ast.FunctionDef)and f.name in ('candidates','penetrating','exact'):exec(compile(ast.Module(body=[f],type_ignores=[]),str(GATE),'exec'),globals())
ext=np.zeros(len(T),bool);ext[model.triangle_indices_for_group('skin_exterior')]=True
Q0=np.asarray(V,float)[T];L0=np.cross(Q0[:,1]-Q0[:,0],Q0[:,2]-Q0[:,0]);ar0=np.linalg.norm(L0,axis=1);N0=L0/np.maximum(ar0[:,None],1e-300)
def geometry(v):
 t=time.perf_counter();q=np.asarray(v,float);pairs=set(map(tuple,exact(q,T,np.ones(len(T),bool)).tolist()));ep={p for p in pairs if ext[list(p)].all()};x=q[T];l=np.cross(x[:,1]-x[:,0],x[:,2]-x[:,0]);ar=np.linalg.norm(l,axis=1);n=l/np.maximum(ar[:,None],1e-300);ok=(ar0>1e-14)&(ar>1e-14);ra=ar[ok]/ar0[ok];dot=np.clip((n[ok]*N0[ok]).sum(1),-1,1);dd=np.linalg.norm(q-V,axis=1)/H
 g={'strictWholePairs':len(pairs),'strictSkinExteriorSelfPairs':len(ep),'degenerateArea2LE1e-14':int((ar<=1e-14).sum()),'trianglesAreaRatioBelow0.1':int((ra<.1).sum()),'negativeFacetDotVsMeanCount':int((dot<0).sum()),'maxDisplacementHeadH':float(dd.max()),'widthRatioVsMean':float(np.ptp(v[:,0])/np.ptp(V[:,0])),'heightRatioVsMean':float(np.ptp(v[:,1])/H),'geometryCheckSeconds':time.perf_counter()-t}
 return g,pairs,ep
results={};views=[]
for role in roles:
 fit=[r for r in cfg['roster']if r['role']==role and r['split']=='fit'];held=next(r for r in cfg['roster']if r['role']==role and r['split']=='held')
 d=np.load(SENS/'fit'/f'{role}-C96.npz');z=np.load(P/'fit'/f'{role}-HRNet.npz')
 assert digest(z['coef'])==train['roles'][role]['hrnetCandidateCoeffSHA256']and digest(z['vertices'])==train['roles'][role]['hrnetCandidateVSHA256']
 # Both arms exact official forward on stored float32 coefficients;
 # shape double coefficients for mathematically identical camera solver.
 for x in (d,z):
  v,l=model.vertices_and_landmarks(lmtype,identity=x['coef']);assert np.array_equal(v,x['vertices'])
  f=np.array([l[inds].mean(0)for inds in cfg['points'].values()]);assert np.array_equal((f-O)*axis/H,x['actualLandmarks'])
 cm=camera(shape(d['coeffDouble']),held,True)[0];ch=camera(shape(z['coeffDouble']),held,True)[0];ca=camera(base,held,True)[0]
 A=eval_row(held,base,ca,True);B=eval_row(held,d['actualLandmarks'],cm,True);C=eval_row(held,z['actualLandmarks'],ch,True)
 assert abs(B['maePx']-manualEval['roles'][role]['arms']['C96']['held']['maePx'])<1e-6
 g0,p0,e0=geometry(d['vertices']);g,p1,e1=geometry(z['vertices'])
 assert g0['strictWholePairs']==manualEval['roles'][role]['arms']['C96']['geometry']['strictPairCount']and g0['strictSkinExteriorSelfPairs']==manualClass['roles'][role]['C96']['skinExteriorSelfPairs']
 g['newStrictWholePairsVsManual']=len(p1-p0);g['removedStrictWholePairsVsManual']=len(p0-p1);g['newExteriorStrictPairsVsManual']=len(e1-e0);g['removedExteriorStrictPairsVsManual']=len(e0-e1)
 info={'meanHeld':A,'manualC96Held':B,'hrnetC96Held':C,'relativeHRNetGainVsManual':float((B['maePx']-C['maePx'])/B['maePx']),'manualOriginalHeldGate':bool((A['maePx']-B['maePx'])/A['maePx']>=.15 and B['maePx']<=7),'hrnetOriginalHeldGate':bool((A['maePx']-C['maePx'])/A['maePx']>=.15 and C['maePx']<=7),'manualGeometry':g0,'hrnetGeometry':g,'sameModelAndTopology':True,'manualHeldCamera':cm.tolist(),'hrnetHeldCamera':ch.tolist(),'manualFitSourceCamera':d['trainingCameras'].tolist(),'hrnetFitSourceCamera':z['trainingCameras'].tolist()}
 results[role]=info;print(role,'held mean/manual/HRNet',A['maePx'],B['maePx'],C['maePx'],'strict whole manual/HRNet',g0['strictWholePairs'],g['strictWholePairs'],'exterior',g0['strictSkinExteriorSelfPairs'],g['strictSkinExteriorSelfPairs'],flush=True)
 r=fit[0];views.append((role,'front fit',r,camera(base,r)[0],d['trainingCameras'][0],z['trainingCameras'][0],d,z));views.append((role,'previous held',held,ca,cm,ch,d,z))
# Actual original renderer, fixed canvas without reframe. Each source
# manual crop and actual stock-style clay with both training inputs. Use
# same original renderer (not source image translation).
W=218;hh=256;top=48;board=Image.new('RGB',(5*W,top+len(views)*hh),'white');draw=ImageDraw.Draw(board);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',12);b=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',13)
for j,t in enumerate(('Actual source','Original mean GNM','Manual points → C96','HRNet points → C96','HRNet fit / manual overlay')):draw.text((j*W+5,8),t,font=b,fill='black')
draw.text((5,28),'Same human parametric neutral identity, ±3/ridge3/≤96; cyan actual manual feature, yellow projected HRNet-fit shape, red residual',font=font,fill='black')
for j,(role,label,r,c0,cm,ch,d,z)in enumerate(views):
 im=Image.open(ROOT/'inputs'/r['input']).convert('RGB');dr=ImageDraw.Draw(im)
 for k,(x,y)in r['points'].items():
  dr.ellipse((x-2.5,y-2.5,x+2.5,y+2.5),fill='#00e5ef')
 if label=='front fit':
  for k,(x,y)in pred[(role,r['frame'])]['semanticPoints'].items():dr.ellipse((x-1.5,y-1.5,x+1.5,y+1.5),fill='#ff9821')
 v0=render(V,c0,model);v1=render(d['vertices'],cm,model);v2=render(z['vertices'],ch,model);v3=v2.copy();dr=ImageDraw.Draw(v3)
 for k,(x,y)in r['points'].items():
  if label=='previous held'and k in r['registration_anchors']:continue
  u,v=proj(z['actualLandmarks'][[names.index(k)]],ch)[0];dr.ellipse((u-2,v-2,u+2,v+2),fill='#f5d500');dr.line((x,y,u,v),fill='#e42c6b',width=1)
 for k,x in enumerate([im,v0,v1,v2,v3]):board.paste(x.resize((W,W)),(k*W,top+j*hh))
 if label=='previous held':
  q=results[role];cap=f"{role.capitalize()} historical held frame {r['frame']} : mean {q['meanHeld']['maePx']:.2f}px, manual C96 {q['manualC96Held']['maePx']:.2f}px, HRNet C96 {q['hrnetC96Held']['maePx']:.2f}px"
 else:
  x=train['roles'][role];cap=f"{role.capitalize()} front training frame {r['frame']} : manual target / HRNet observations substituted (orange source marks).  Manual residual {x['manualTrainingAgainstManual'][0]['maePx']:.2f}px, HRNet fit vs manual {x['hrnetTrainingAgainstManualNotObjective'][0]['maePx']:.2f}px"
 draw.text((5,top+j*hh+W+5),cap,font=b,fill='black')
board.save(out/'actual-hrnet-to-gnm.jpg',quality=92)
res={'scope':'Actual two-view HRNet-observation replacement into original small bounded human GNM neutral C96 fit. Same per-arm alternating camera method/nominal angles/bounds, independently re-estimated camera numeric values. Actual held manual registration-only anchors and non-anchor score, previously seen source but no held shape objective. Prior manual C96 exact artifact reused and re-forwarded. No expression/pose/GMR/mesh tuning. Strict intersections existing anatomy; skin_exterior group self separately; shared-index/tangent/coplanar omitted. No artistic acceptance.', 'freezeSha256':sh(P/'freeze.json'),'trainingReceiptSha256':sh(P/'fit/training-results.json'),'priorManualC96ResultSha256':sh(SENS/'evaluation/result.json'),'roles':results,'manualOriginalAllThreePass':all(x['manualOriginalHeldGate']for x in results.values()),'hrnetOriginalAllThreePass':all(x['hrnetOriginalHeldGate']for x in results.values()),'runtime':{'numpy':np.__version__,'architecture':platform.machine(),'threads':2,'peakRSSMiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024},'boardSha256':sh(out/'actual-hrnet-to-gnm.jpg')}
dump(out/'result.json',res);print('result',sh(out/'result.json'),'board',res['boardSha256'],flush=True)
