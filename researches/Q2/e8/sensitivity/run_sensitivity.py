"""Q2/e8 CPU bound/convergence sensitivity on exact pinned actual GNM inputs.
Use frozen original shape, cameras, feature mapping, objective and renderer.
Fit and score separately; official input paths external and read-only.
"""
import os,sys,time,json,hashlib,resource,platform,math,ast,argparse
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares,lsq_linear
from scipy.spatial.transform import Rotation
from PIL import Image,ImageDraw,ImageFont
from gnm.shape import gnm_numpy,gnm_landmarks
P=Path(__file__).resolve().parent
arg=argparse.ArgumentParser();arg.add_argument('stage',choices=['fit','evaluate']);arg.add_argument('--original',type=Path,required=True);arg.add_argument('--strict-gate',type=Path,required=True);a=arg.parse_args()
ROOT=a.original.resolve();gate=a.strict_gate.resolve()
def sh(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,obj):p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
s=ROOT/'run.py';cfg=json.loads((ROOT/'config.json').read_text())
assert sh(s)=='f8b68e2d12c82e3ff1d4502ee6e554506dd76d27e9a3a0c48a4816f91a3d2ec3'
assert sh(ROOT/'config.json')=='fa4452242ce4c8262cb9b58c0bb202db9dec52886794810902bef788c7b109d5'
assert sh(gate)=='4204fede715e5206901397319e660751fbf72c2168a40cf807ad2c4418ff2a9c'
assert cfg['fit']=={'head_identity_dims':170,'bounds':[-3,3],'ridge_px_per_coefficient':3,'alternating_iterations':12,'early_stop_coeff_norm':.01,'expression_zero':True}
for r in cfg['roster']:assert sh(ROOT/'inputs'/r['input'])==r['sha256']
weights=ROOT/'weights';assert sh(weights/'gnm_head.npz')==cfg['model_sha256']
t0=time.perf_counter();model=gnm_numpy.GNM.from_custom_file(weights/'gnm_head.npz');load_sec=time.perf_counter()-t0;lmtype=gnm_landmarks.GNMLandmarksType.HEAD_SPARSE_68
V,S=model.vertices_and_landmarks(lmtype);T=np.array(model.triangles,dtype=np.int32)
assert np.isfinite(V).all()and S.shape==(68,3)and model.identity_dim==253 and model.expression_dim==383
# Direct exact original source block for model-dependent sparse basis and
# source-to-model landmark indexing. No downstream GLR/inference/held call.
src=s.read_text()
exec(compile(src[src.index('landcfg=gnm_landmarks'):src.index('# Three preselected semantic controls')],str(s),'exec'),globals())
for f in ast.parse(src).body:
 if isinstance(f,ast.FunctionDef)and f.name in ('camera_rotate','proj','shape','selected','cam_bounds','camera','eval_row','render'):
  exec(compile(ast.Module(body=[f],type_ignores=[]),str(s),'exec'),globals())
roles=('pilot','manju','willow');arms=(('B12',3.,12),('C96',3.,96),('D96',6.,96))
def stats(a):
 return {'min':float(np.min(a)),'median':float(np.median(a)),'p95':float(np.quantile(a,.95)),'max':float(np.max(a))}
def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def fit_only(fit,bound,itmax):
 # Original per-view cameras and exactly original alternating routine.
 # Numerical objective and ridge are unchanged. Only bound/cap differ.
 t=time.perf_counter()
 ca=[camera(base,r)[0]for r in fit];cs=[c.copy()for c in ca];a=np.zeros(I);last=0.;path=[];iters=0
 def energy(a,cs):
  p=shape(a);ss=0.
  for r,c in zip(fit,cs):
   inds,z=selected(r);ss+=float(((proj(p[inds],c)-z)**2).sum())
  reg=float(((a*cfg['fit']['ridge_px_per_coefficient'])**2).sum())
  return [ss,reg,ss+reg]
 ini=energy(a,cs)
 for k in range(itmax):
  mats=[];tar=[]
  for r,c in zip(fit,cs):
   ix3,q=selected(r)
   R=Rotation.from_euler('xyz',[c[1],c[0],c[2]],degrees=True).as_matrix()
   A=(basis[:,ix3,:]@R.T)[...,:2]*[c[3],-c[3]]
   mats.append(A.transpose(1,2,0).reshape(-1,I));tar.append((q-proj(base[ix3],c)).reshape(-1))
  mats.append(np.eye(I)*cfg['fit']['ridge_px_per_coefficient']);tar.append(np.zeros(I))
  z=lsq_linear(np.vstack(mats),np.concatenate(tar),bounds=(-bound,bound),lsmr_tol='auto',max_iter=50)
  aa=z.x;p=shape(aa);cs=[camera(p,r,False,c)[0]for r,c in zip(fit,cs)];iters=k+1
  last=float(np.linalg.norm(aa-a));a=aa
  path.append({'iteration':iters,'lastDeltaNorm':last,'energy':energy(a,cs),'atBound':int((abs(a)>bound-.001).sum()),'solverStatus':int(z.status),'solverOptimality':float(z.optimality),'solverIterations':int(z.nit)})
  if last<cfg['fit']['early_stop_coeff_norm']:break
 tfit=time.perf_counter()-t;coef=np.zeros(model.identity_dim,np.float32);coef[:I]=a
 te=time.perf_counter();v,ss=model.vertices_and_landmarks(lmtype,identity=coef);evalt=time.perf_counter()-te
 got=np.array([np.mean(ss[inds],axis=0)for inds in cfg['points'].values()]);actual=(got-O)*axis/H;err=float(np.max(abs(actual-shape(a))));assert err<2e-5
 return {'bound':bound,'maxIterations':itmax,'iterations':iters,'lastCoefficientDelta':last,'convergedOriginalTolerance':last<.01,'identityRms':float(np.sqrt(np.mean(a*a))),'identityMaxAbs':float(np.max(abs(a))),'identityAtBoundCount':int((abs(a)>bound-.001).sum()),'identityAbsAbove3Count':int((abs(a)>3.001).sum()),'fitSeconds':tfit,'finalOfficialEvaluationSeconds':evalt,'sparseOfficialDeviationHeadH':err,'initialObjective':ini,'finalObjective':path[-1]['energy'],'train':[eval_row(r,actual,c,False)for r,c in zip(fit,cs)],'trace':path},coef,v,cs,actual,a
if a.stage=='fit':
 out=P/'fit';out.mkdir(exist_ok=False);rows={}
 for role in roles:
  fit=[r for r in cfg['roster']if r['role']==role and r['split']=='fit'];assert len(fit)==2,[(r['frame'],r['split'])for r in cfg['roster']if r['role']==role]
  rows[role]={}
  for arm,bd,cap in arms:
   row,coef,v,cs,actual,coeffDouble=fit_only(fit,bd,cap)
   if arm=='B12':
    prev=np.load(ROOT/'out'/f'{role}-candidate-private.npz');row['originalStoredCoeffExact']=bool(np.array_equal(coef,prev['coefficients']));row['originalStoredGeometryExact']=bool(np.array_equal(v,prev['vertices']));row['originalMaxAbsCoefficientDelta']=float(np.max(abs(coef-prev['coefficients'])));row['originalMaxAbsGeometryDelta']=float(np.max(abs(v-prev['vertices'])));assert np.array_equal(T,prev['triangles'])and row['originalStoredCoeffExact']and row['originalStoredGeometryExact'],(role,row['originalMaxAbsCoefficientDelta'])
   np.savez_compressed(out/f'{role}-{arm}.npz',coef=coef,vertices=v,trainingCameras=np.asarray(cs),actualLandmarks=actual,coeffDouble=coeffDouble)
   row['coefficientSha256']=digest(coef);row['verticesSha256']=digest(v);rows[role][arm]=row
   print(role,arm,'iter',row['iterations'],'delta',row['lastCoefficientDelta'],'bounds',row['identityAtBoundCount'],'train objective',row['finalObjective'],'seconds',row['fitSeconds'],flush=True)
 dump(out/'training-results.json',{'scope':'Training only; no held per-role source point or camera opened in fit_only.', 'modelWeightSha256':cfg['model_sha256'],'topologySha256':digest(T),'machine':{'threads':cfg['threads'],'numpy':np.__version__,'python':sys.version,'architecture':platform.machine(),'logicalCPU':os.cpu_count(),'coldLoadSec':load_sec},'roles':rows})
 manifest={str(f.relative_to(P)):sh(f)for f in sorted(out.iterdir())};manifest.update({k:sh(P/k)for k in ('run_sensitivity.py','protocol.json')})
 dump(P/'freeze.json',{'files':manifest,'original':{'config':sh(ROOT/'config.json'),'run':sh(s),'referenceResult':sh(ROOT/'out/result.json'),'model':cfg['model_sha256'],'strictGate':sh(gate),'pinnedCandidateFiles':{r:sh(ROOT/'out'/f'{r}-candidate-private.npz')for r in roles}},'fitCompletedBeforeHeldEpoch':time.time()})
 print('freeze',sh(P/'freeze.json'),flush=True);sys.exit(0)
# Evaluation is a separate invocation, after all C96/D96 candidates frozen.
assert (P/'freeze.json').is_file()and not(P/'evaluation').exists()
fr=json.loads((P/'freeze.json').read_text());assert all(sh(P/f)==h for f,h in fr['files'].items());assert fr['original']['referenceResult']==sh(ROOT/'out/result.json')and all(sh(ROOT/'out'/f'{r}-candidate-private.npz')==h for r,h in fr['original']['pinnedCandidateFiles'].items())
out=P/'evaluation';out.mkdir()
orig=json.loads((ROOT/'out/result.json').read_text());train=json.loads((P/'fit/training-results.json').read_text())
# Actual same stored geometry. Strict canonical pair identity in source
# global index domain, exact tangencies/shared-index/coplanar excluded.
# Distinguish already-existing anatomical intersections and newly
# introduced pairs; "visible-only" means original renderer face group,
# not proof a face is visible in all camera images.
spec=ast.parse(gate.read_text());from scipy.spatial import cKDTree
for fn in spec.body:
 if isinstance(fn,ast.FunctionDef)and fn.name in ('candidates','penetrating','exact'):
  exec(compile(ast.Module(body=[fn],type_ignores=[]),str(gate),'exec'),globals())
visT=np.array(model.triangles_group('~eye_exteriors'),int);mp={tuple(row):i for i,row in enumerate(T)};vis=np.zeros(len(T),bool)
for tr in visT:vis[mp[tuple(tr)]]=True
def tri_measure(v):
 Q=np.asarray(v,float)[T];n=np.cross(Q[:,1]-Q[:,0],Q[:,2]-Q[:,0]);a=np.linalg.norm(n,axis=1);return n/np.maximum(a[:,None],1e-300),a
n0,a0=tri_measure(V)
def geometry(v):
 t=time.perf_counter();q=np.asarray(v,float);n,a=tri_measure(q);valid=(a>1e-14)&(a0>1e-14)
 ratio=a[valid]/a0[valid];dot=np.clip((n[valid]*n0[valid]).sum(1),-1,1)
 pairs=exact(q,T,np.ones(len(T),bool));pairs=set(map(tuple,pairs.tolist()));visible={p for p in pairs if vis[list(p)].all()}
 z=np.linalg.norm(q-V,axis=1)/H
 return {'strictPairCount':len(pairs),'visibleGroupPairCount':len(visible),'degenerateArea2LE1e-14':int((a<=1e-14).sum()),'visibleDegenerateArea2LE1e-14':int(((a<=1e-14)&vis).sum()),'triangleAreaRatioP01':float(np.quantile(ratio,.01)),'triangleAreaRatioMin':float(ratio.min()),'facesAreaRatioBelow0.1':int((ratio<.1).sum()),'negativeFacetDotVsMeanCount':int((dot<0).sum()),'facetAngleVsMeanP95Deg':float(np.degrees(np.arccos(np.quantile(dot,.05)))),'maxDisplacementHeadHeight':float(z.max()),'rmsDisplacementHeadHeight':float(np.sqrt(np.mean(z*z))),'meshHeightRatioVsMean':float(np.ptp(v[:,1])/H),'meshWidthRatioVsMean':float(np.ptp(v[:,0])/np.ptp(V[:,0])),'geometryCheckSec':float(time.perf_counter()-t)},pairs,visible
gt=time.perf_counter();meanGeom,mpairs,mvis=geometry(V);print('mean actual geometry',meanGeom,flush=True)
results={};held_images={};render_t=time.perf_counter()
for role in roles:
 r=next(r for r in cfg['roster']if r['role']==role and r['split']=='held')
 # unchanged original held alignment uses anchors only (rest of points
 # evaluated once below). Separate physical source/role output.
 ha=camera(base,r,True)[0];A=eval_row(r,base,ha,True);baseline=next(x for x in orig['roles']if x['role']==role)
 assert abs(A['maePx']-baseline['A'][-1]['maePx'])<1e-6
 results[role]={'A':A,'arms':{}};held_images[role]=[(V,ha,base)]
 for arm,bd,cap in arms:
  d=np.load(P/'fit'/f'{role}-{arm}.npz');v=d['vertices'];coef=d['coef'];actual=d['actualLandmarks'];assert digest(coef)==train['roles'][role][arm]['coefficientSha256']and digest(v)==train['roles'][role][arm]['verticesSha256']
  # Exact original uses double parameter prediction for camera, but
  # actual official Float32 mesh landmarks for the measured residual.
  # Exact double fit coefficients were frozen in the private candidate.
  p=shape(d['coeffDouble']);hc=camera(p,r,True)[0];row=eval_row(r,actual,hc,True)
  if arm=='B12': assert abs(row['maePx']-baseline['B'][-1]['maePx'])<1e-6
  geom,pairs,vpairs=geometry(v)
  if arm=='B12':bpairs,bvis=pairs,vpairs
  geom.update({'newStrictPairsVsMean':len(pairs-mpairs),'removedStrictPairsVsMean':len(mpairs-pairs),'newVisiblePairsVsMean':len(vpairs-mvis),'newStrictPairsVsB12':len(pairs-bpairs),'removedStrictPairsVsB12':len(bpairs-pairs),'newVisiblePairsVsB12':len(vpairs-bvis)})
  result={'held':row,'cameraAll':hc.tolist(),'relativeGainVsMean':(A['maePx']-row['maePx'])/A['maePx'],'originalHeldGate':bool((A['maePx']-row['maePx'])/A['maePx']>=.15 and row['maePx']<=7),'geometry':geom}
  results[role]['arms'][arm]=result;held_images[role].append((v,hc,actual));print(role,arm,'held',row['maePx'],'full intersections',geom['strictPairCount'],'new vsB12 visible',geom['newVisiblePairsVsB12'],'fold dot',geom['negativeFacetDotVsMeanCount'],flush=True)
# Exact original renderer, no held-driven parameter change. Separate
# source vs shapes + red held predicted markers, registration indicated.
W=258;Hrow=288;top=48;board=Image.new('RGB',(5*W,top+len(roles)*Hrow),'white');dd=ImageDraw.Draw(board)
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',13);bold=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',14)
for j,x in enumerate(('Actual held reference','Mean GNM','±3 · 12 iterations','±3 · ≤96 iterations','±6 · ≤96 iterations')):dd.text((j*W+5,8),x,fill='black',font=bold)
dd.text((5,28),'Cyan = registration anchors • magenta = held manual features • yellow = predicted held features (overlay only)',fill='black',font=font)
for j,role in enumerate(roles):
 r=next(r for r in cfg['roster']if r['role']==role and r['split']=='held');im=Image.open(ROOT/'inputs'/r['input']).convert('RGB');dr=ImageDraw.Draw(im)
 for k,(x,y)in r['points'].items():
  col='#00d8f0'if k in r['registration_anchors']else'#ff00b0';dr.ellipse((x-2.2,y-2.2,x+2.2,y+2.2),fill=col)
 board.paste(im.resize((W,W)),(0,top+j*Hrow))
 for k,(v,c,land)in enumerate(held_images[role],1):
  im=render(v,c,model);dr=ImageDraw.Draw(im)
  for n,(x,y)in r['points'].items():
   if n in r['registration_anchors']:continue
   a0,b0=proj(land[[names.index(n)]],c)[0];dr.line((x,y,a0,b0),fill='#f23fbe',width=1);dr.ellipse((a0-2,b0-2,a0+2,b0+2),fill='#ffc800')
  board.paste(im.resize((W,W)),(k*W,top+j*Hrow))
 mean=results[role]['A']['maePx'];vals=[results[role]['arms'][arm]['held']['maePx']for arm,_,_ in arms]
 dd.text((8,top+j*Hrow+W+5),f'{role.capitalize()} actual held MAE: {mean:.2f} / {vals[0]:.2f} / {vals[1]:.2f} / {vals[2]:.2f} px',font=bold,fill='black')
board.save(out/'actual-comparison.jpg',quality=91)
result={'scope':'Controlled sensitivity on historical previously evaluated held roles, not fresh blind data. Only iterations/bounds vary; no GLR repeat, no additional expression terms, source camera/registration and model mapping exact. Same model, training inputs and renderer. No artistic pass claimed. Strict gate excludes tangent/coplanar/shared-index contacts; negative normal dot vs mean is not proof of winding flip.', 'freezeSha256':sh(P/'freeze.json'),'meanGeometry':meanGeom,'roles':results,'trainingSha256':sh(P/'fit/training-results.json'),'actualBoardSha256':sh(out/'actual-comparison.jpg'),'matchedOriginalGateAllThree':{arm:all(results[r]['arms'][arm]['originalHeldGate']for r in roles)for arm,_,_ in arms},'geometryAndRenderSeconds':time.perf_counter()-gt,'peakRSSMiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}
dump(out/'result.json',result);print('result',sh(out/'result.json'),'board',result['actualBoardSha256'],flush=True)
