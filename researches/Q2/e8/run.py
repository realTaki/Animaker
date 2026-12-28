"""Pinned actual GNM/GLR lightweight CPU trial; authoring/analysis only."""
import os,sys,time,json,hashlib,resource,platform,math
from pathlib import Path
START=time.perf_counter()
import numpy as np
from scipy.optimize import least_squares,lsq_linear
from scipy.spatial.transform import Rotation
from PIL import Image,ImageDraw
from gnm.shape import gnm_numpy,gnm_landmarks
from ai_edge_litert.interpreter import Interpreter
ROOT=Path(__file__).resolve().parent
cfg=json.loads((ROOT/'config.json').read_text())
out=ROOT/'out';out.mkdir(exist_ok=False)
def sh(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def stats(v):
 return dict(medianMs=float(np.median(v)*1000),minMs=float(np.min(v)*1000),maxMs=float(np.max(v)*1000),n=len(v))
def ma(a,b):return float(np.linalg.norm(np.asarray(a)-np.asarray(b),axis=1).mean())
def elapsed(t):return time.perf_counter()-t
for r in cfg['roster']:assert sh(ROOT/'inputs'/r['input'])==r['sha256']
weights=ROOT/'weights'
assert sh(weights/'gnm_head.npz')==cfg['model_sha256'] and sh(weights/'glr_head_small.tflite')==cfg['glr_sha256']
import_s=elapsed(START); t=time.perf_counter()
model=gnm_numpy.GNM.from_custom_file(weights/'gnm_head.npz')
load=elapsed(t);tn=time.perf_counter()
lmtype=gnm_landmarks.GNMLandmarksType.HEAD_SPARSE_68
V,S=model.vertices_and_landmarks(lmtype)
first_mesh=elapsed(tn)
T=np.array(model.triangles,dtype=np.int32)
assert np.isfinite(V).all() and S.shape==(68,3) and model.identity_dim==253 and model.expression_dim==383
ms=[]
for i in range(cfg['measure']['model_runtime_repeats']):
 t=time.perf_counter();vv=model();ms.append(elapsed(t))
 assert np.array_equal(vv,V)
print('Shape cold',load,'warm',stats(ms),flush=True)
landcfg=gnm_landmarks.load_landmarks(lmtype)
names=list(cfg['points'])
f=np.array([[np.mean(S[inds],axis=0) for inds in cfg['points'].values()]])[0]
ix=landcfg.indices;ww=landcfg.weights
I=cfg['fit']['head_identity_dims'];B=np.asarray(model.vertex_identity_basis[:I],dtype=np.float64)
raw_sparse_basis=np.sum(B[:,ix,:]*ww[None,:,:,None],axis=2)
Fbasis=np.array([np.mean(raw_sparse_basis[:,inds,:],axis=1) for inds in cfg['points'].values()]).transpose(1,0,2)
axis=np.sign([S[45,0]-S[36,0],S[27,1]-S[8,1],S[30,2]-.5*(S[0,2]+S[16,2])])
assert (axis!=0).all()
H=float(np.ptp(V[:,1])); O=np.mean(f,axis=0)
base=(f-O)*axis/H;basis=Fbasis*axis[None,None,:]/H
# Exact official full forward agreement at an arbitrary in-bounds single identity change.
check=np.zeros(model.identity_dim,np.float32);check[0]=2
vv,ss=model.vertices_and_landmarks(lmtype,identity=check)
expected=f+2*Fbasis[0];got=np.array([np.mean(ss[inds],axis=0) for inds in cfg['points'].values()])
linerr=float(np.max(abs(got-expected))/H);assert linerr<2e-5
# Three preselected semantic controls: head identity, left eye expression, lower-face expression.
pert=[]
for label,kind,j in [('head-PC0','identity',0),('left-eye-PC0','expression',0),('lower-face-PC0','expression',200)]:
 x=np.zeros(getattr(model,kind+'_dim'),np.float32);x[j]=2;t=time.perf_counter();v=model(**{kind:x});sec=elapsed(t)
 disp=np.linalg.norm(v-V,axis=1)/H
 pert.append(dict(label=label,kind=kind,index=j,parameterName=str(getattr(model,kind+'_names')[j]),seconds=sec,maxHeadH=float(disp.max()),rmsHeadH=float(np.sqrt(np.mean(disp**2))),affectedAt1e3HeadH=int((disp>.001).sum()),topologyExact=bool(np.array_equal(T,model.triangles))))
# Direct official raw LiteRT serving signature; no full detector or GMR.
t=time.perf_counter();it=Interpreter(model_path=str(weights/'glr_head_small.tflite'),num_threads=cfg['threads'])
it.allocate_tensors();load_glr=elapsed(t);sig=it.get_signature_runner('serving_default')
md=json.loads((weights/'glr_metadata.json').read_text())['signatures'][0]['tasks'][0]['landmarks']
ids=np.array(md['landmark_indices'][:663],int)
D=np.linalg.norm(f[:,None,:]-V[ids][None,:,:],axis=-1)/H
nearidx=D.argmin(1);nd=D[np.arange(len(names)),nearidx]
valid=nd<=cfg['glr']['nearest_sparse_vertex_max_relative_head_height']
first_glr=None; glrrows=[];glr_outputs={}
for r in cfg['roster']:
 im=Image.open(ROOT/'inputs'/r['input']).convert('RGB');pts=np.array(list(r['points'].values()))
 a0=pts.min(0);a1=pts.max(0);c=(a0+a1)/2;sz=float(np.max(a1-a0)*1.6);c[1]-=.10*sz
 x0,y0=c-sz/2;scale=sz/448
 small=im.transform((448,448),Image.Transform.AFFINE,(scale,0,x0,0,scale,y0),resample=Image.Resampling.BILINEAR)
 for label,img,mapping in [('head',im,(1,0,0)),('faceRegistered',small,(scale,x0,y0))]:
  arr=np.asarray(img,dtype=np.uint8)[None]
  t=time.perf_counter();pred=sig(image=arr);sec=elapsed(t)
  if first_glr is None:first_glr=sec
  ts=[]
  for k in range(cfg['glr']['repeat_per_input']):
   t=time.perf_counter();p2=sig(image=arr);ts.append(elapsed(t))
   assert np.allclose(pred['landmarks_pixel'],p2['landmarks_pixel'],atol=1e-5)
  q=pred['landmarks_pixel'][0]*mapping[0]+np.array(mapping[1:]);sigma=np.sqrt(pred['landmarks_variances'][0,:,0])*mapping[0]
  assert q.shape==(729,2) and np.isfinite(q).all() and np.isfinite(sigma).all()
  glr_outputs[(r['input'],label)]=(q,sigma)
  ix2=[i for i,n in enumerate(names) if n in r['points'] and valid[i]]; a=np.array([r['points'][names[i]] for i in ix2]);b=q[nearidx[ix2]]
  err=np.linalg.norm(a-b,axis=1); glrrows.append(dict(role=r['role'],frame=r['frame'],crop=label,manualMappedCount=len(ix2),manualPointMaePx=float(err.mean()),within5Px=int((err<=5).sum()),meanSigmaPx=float(sigma[nearidx[ix2]].mean()),warm=stats(ts),firstInCropSeconds=sec))
print('GLR cold',load_glr,'first',first_glr,'warm',float(np.median([x['warm']['medianMs'] for x in glrrows])),flush=True)
# Weak-perspective camera: actual source frames have uncertain yaw. Shape remains shared.
# Coordinates normalized using actual mesh height; orientation frozen from sparse landmarks.
def camera_rotate(p,c):return p@Rotation.from_euler('xyz',[c[1],c[0],c[2]],degrees=True).as_matrix().T
def proj(p,c):return camera_rotate(p,c)[:,:2]*[c[3],-c[3]]+c[4:6]
def shape(a):return base+np.tensordot(a,basis,axes=1)
def selected(r,anchors=False):
 points=r['points']; keys=r['registration_anchors'] if anchors else list(points)
 i=np.array([names.index(k) for k in keys]);p=np.array([points[k] for k in keys],float);return i,p
def cam_bounds(r):
 y=r['yaw_nominal'];return ([y-25,-12,-12,150,0,0],[y+25,12,12,1200,448,448])
def camera(p,r,anchors=False,init=None):
 i,q=selected(r,anchors)
 if init is None: init=[r['yaw_nominal'],0,0,500,224,240]
 lo,hi=cam_bounds(r)
 z=least_squares(lambda c:(proj(p[i],c)-q).ravel(),init,bounds=(lo,hi),max_nfev=80)
 return z.x,z.nfev
def eval_row(r,p,c,held):
 keys=[k for k in r['points'] if not held or k not in r['registration_anchors']]
 idx=[names.index(k) for k in keys]; ref=np.array([r['points'][k] for k in keys]);xy=proj(p[idx],c);err=np.linalg.norm(ref-xy,axis=1)
 return dict(frame=r['frame'],count=len(keys),maePx=float(err.mean()),maxPx=float(err.max()),cameraYawDeg=float(c[0]),cameraPitchDeg=float(c[1]),cameraScalePx=float(c[3]),keys=keys)
roles=[];models={};rolecam={}
for role in ('pilot','manju','willow'):
 vv=[r for r in cfg['roster'] if r['role']==role];fit=vv[:2];held=vv[2];t=time.perf_counter()
 ca=[camera(base,r)[0] for r in fit];ha=camera(base,held,True)[0]
 resultA=[eval_row(r,base,c,False) for r,c in zip(fit,ca)]+[eval_row(held,base,ha,True)]
 timeA=elapsed(t); t=time.perf_counter()
 a=np.zeros(I);cs=[c.copy() for c in ca];last=0;iters=0
 # Linear ridge with bound-constrained coefficients on two fixed-view projections.
 for k in range(cfg['fit']['alternating_iterations']):
  mats=[];tar=[]
  for r,c in zip(fit,cs):
   ix3,q=selected(r)
   R=Rotation.from_euler('xyz',[c[1],c[0],c[2]],degrees=True).as_matrix()
   A=(basis[:,ix3,:]@R.T)[...,:2]*[c[3],-c[3]]
   mats.append(A.transpose(1,2,0).reshape(-1,I));tar.append((q-proj(base[ix3],c)).reshape(-1))
  mats.append(np.eye(I)*cfg['fit']['ridge_px_per_coefficient']);tar.append(np.zeros(I))
  aa=lsq_linear(np.vstack(mats),np.concatenate(tar),bounds=tuple(cfg['fit']['bounds']),lsmr_tol='auto',max_iter=50).x
  p=shape(aa);cs=[camera(p,r,False,c)[0] for r,c in zip(fit,cs)];iters=k+1
  last=float(np.linalg.norm(aa-a));a=aa
  if last<cfg['fit']['early_stop_coeff_norm']:break
 p=shape(a);ch=camera(p,held,True)[0]
 timeB=elapsed(t)
 coeff=np.zeros(model.identity_dim,dtype=np.float32);coeff[:I]=a
 t=time.perf_counter();vb,lmb=model.vertices_and_landmarks(lmtype,identity=coeff);finaleval=elapsed(t)
 pf=np.array([np.mean(lmb[inds],axis=0) for inds in cfg['points'].values()])
 actual=(pf-O)*axis/H;err=float(np.max(abs(actual-p)));assert err<2e-5
 resultB=[eval_row(r,actual,c,False) for r,c in zip(fit,cs)]+[eval_row(held,actual,ch,True)]
 ar,br=resultA[-1]['maePx'],resultB[-1]['maePx'];gain=(ar-br)/ar
 row=dict(role=role,A=resultA,B=resultB,relativeHeldGain=gain,passesHeldGate=bool(gain>=cfg['measure']['held_relative_improvement_min'] and br<=cfg['measure']['held_nonregistration_mae_max_px']),baselineSeconds=timeA,fitSeconds=timeB,finalOfficialEvaluationSeconds=finaleval,iterations=iters,lastCoefficientDelta=last,identityRms=float(np.sqrt(np.mean(a*a))),identityAtBoundCount=int((abs(a)>2.999).sum()),sparseOfficialMaxDeviationHeadH=err)
 roles.append(row);models[role]=vb;rolecam[role]=(ca+[ha],cs+[ch]);np.savez_compressed(out/(role+'-candidate-private.npz'),vertices=vb,triangles=T,coefficients=coeff)
 print(role,'held',ar,br,'fit s',timeB,'pass',row['passesHeldGate'],flush=True)
# Actual software triangle depth render, for independent visual inspection. Same camera per registered view.
def render(v,c,model):
 p=(v-O)*axis/H;rot=camera_rotate(p,c);xy=rot[:,:2]*[c[3],-c[3]]+c[4:6]
 rgb=np.full((448,448,3),238,np.uint8);zbuf=np.full((448,448),-np.inf)
 faces=model.triangles_group('~eye_exteriors')
 xyz=rot[faces];norm=np.cross(xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0]);norm/=np.maximum(1e-12,np.linalg.norm(norm,axis=1))[:,None]
 light=np.array([-.35,.5,.79]); light/=np.linalg.norm(light);g=np.clip(.50+.45*np.abs(norm@light),0,1)
 for itf,(tr,g1) in enumerate(zip(faces,g)):
  q=xy[tr];z=rot[tr,2];mn=np.maximum(0,np.floor(q.min(0)).astype(int));mx=np.minimum(447,np.ceil(q.max(0)).astype(int))
  if np.any(mx<mn):continue
  x,y=np.meshgrid(np.arange(mn[0],mx[0]+1)+.5,np.arange(mn[1],mx[1]+1)+.5)
  a,b,c2=q;de=(b[1]-c2[1])*(a[0]-c2[0])+(c2[0]-b[0])*(a[1]-c2[1])
  if abs(de)<1e-8:continue
  u=((b[1]-c2[1])*(x-c2[0])+(c2[0]-b[0])*(y-c2[1]))/de
  w=((c2[1]-a[1])*(x-c2[0])+(a[0]-c2[0])*(y-c2[1]))/de
  inside=(u>=-1e-6)&(w>=-1e-6)&(u+w<=1+1e-6)
  d=u*z[0]+w*z[1]+(1-u-w)*z[2]
  rect=(slice(mn[1],mx[1]+1),slice(mn[0],mx[0]+1));dest=zbuf[rect];hit=inside&(d>dest);dest[hit]=d[hit]
  rgb[rect][hit]=(np.array([221,209,192])*g1).astype('uint8')
 return Image.fromarray(rgb)
# One actual reader-facing compact board per experiment. Source, fitted shape, GLR overlay.
render_t=time.perf_counter()
board=Image.new('RGB',(4*280,3*318+38),'white');draw=ImageDraw.Draw(board)
for j,lab in enumerate(('Actual source (held)','Mean GNM','Fitted GNM','GLR / manual (face crop)')):draw.text((j*280+8,8),lab,fill='black')
for j,role in enumerate(('pilot','manju','willow')):
 r=[x for x in cfg['roster'] if x['role']==role][-1];A,B=rolecam[role];src=Image.open(ROOT/'inputs'/r['input']).convert('RGB')
 gl=src.copy();p2=ImageDraw.Draw(gl);q,sigma=glr_outputs[(r['input'],'faceRegistered')]
 for n,pix in r['points'].items():
  i=names.index(n);x,y=pix;p2.ellipse((x-3,y-3,x+3,y+3),fill='#00ffff')
  if valid[i]:
   a,b=q[nearidx[i]];p2.ellipse((a-2,b-2,a+2,b+2),fill='#ff2244');p2.line((x,y,a,b),fill='#ff6677',width=1)
 for k,img in enumerate([src,render(V,A[-1],model),render(models[role],B[-1],model),gl]):board.paste(img.resize((280,280)),(k*280,30+j*318))
 rr=roles[j];draw.text((8,311+j*318),f"{role.capitalize()}  |  held mean error {rr['A'][-1]['maePx']:.2f} -> {rr['B'][-1]['maePx']:.2f} px  |  cyan manual / red GLR",fill='black')
board.save(out/'actual-comparison.jpg',quality=90)
render_s=elapsed(render_t)
summary={'scope':cfg['scope'],'machine':{'architecture':platform.machine(),'logicalCPU':os.cpu_count(),'threads':cfg['threads'],'python':sys.version,'numpy':np.__version__,'loadAverage':os.getloadavg(),'peakRSSMiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024},'actualModel':{'vertices':int(V.shape[0]),'triangles':int(T.shape[0]),'identityDim':int(model.identity_dim),'expressionDim':int(model.expression_dim),'joints':int(model.num_joints),'heightModelUnits':H,'zeroRepeatExact':True,'linearFullCheckHeadH':linerr,'identityFirst170NamesRange':[str(model.identity_names[0]),str(model.identity_names[169])]},'timing':{'importsSeconds':import_s,'shapeColdLoadSeconds':load,'firstMeshSeconds':first_mesh,'warmMesh':stats(ms),'glrColdLoadAllocateSeconds':load_glr,'firstGLRSeconds':first_glr,'medianWarmGLRMs':float(np.median([x['warm']['medianMs'] for x in glrrows])),'renderBoardSeconds':render_s,'totalSeconds':elapsed(START)},'perturbations':pert,'glrSparseMapping':[dict(name=n,relativeHeadHeight=float(d),eligible=bool(k)) for n,d,k in zip(names,nd,valid)],'glrRows':glrrows,'roles':roles,'allThreeHeldPass':all(x['passesHeldGate'] for x in roles),'actualBoardSha256':sh(out/'actual-comparison.jpg')}
(out/'result.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
print(json.dumps({k:summary[k] for k in ('machine','actualModel','timing','allThreeHeldPass')},indent=2),flush=True)
