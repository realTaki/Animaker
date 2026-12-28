"""Private free Kaggle matched GNM official-pipeline run (CPU predictors; JAX engine arm)."""
import os,sys,time,json,hashlib,subprocess,urllib.request,concurrent.futures,traceback,resource,platform,importlib.util
from pathlib import Path
START=time.perf_counter()
MODE="__MODE__"
os.environ.update(JAX_PLATFORMS='cpu' if MODE=='cpu' else 'cuda',XLA_PYTHON_CLIENT_PREALLOCATE='false',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
OUT=Path('/kaggle/working')
W=Path('/tmp/animake-gnm-q2e8')
W.mkdir(exist_ok=True);OUT.mkdir(exist_ok=True)
R={'arm':MODE,'status':'started','startedUTC':__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),'python':sys.version,'hardware':{'platform':platform.platform(),'cpu_count':os.cpu_count(),'meminfo':Path('/proc/meminfo').read_text().splitlines()[:3]},'times':{},'cases':[]}
def save():
 R['elapsedSeconds']=time.perf_counter()-START;R['peakRSSMiB']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
 p=OUT/'receipt.tmp';p.write_text(json.dumps(R,indent=2,allow_nan=False)+'\n');p.replace(OUT/'receipt.json')
def log(s):
 print(s,flush=True)
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def fetch(url, dest, expect=None):
 dest.parent.mkdir(parents=True,exist_ok=True)
 with urllib.request.urlopen(url,timeout=180) as f,dest.with_suffix('.part').open('wb') as g:
  while b:=f.read(1024*1024):g.write(b)
 p=dest.with_suffix('.part');got=sha(p)
 if expect is not None and got!=expect:raise ValueError(f"hash mismatch {dest.name} {got}")
 p.replace(dest);return [dest.name,got,dest.stat().st_size]
def timed(name,fn):
 t=time.perf_counter();v=fn();R['times'][name]=time.perf_counter()-t;save();log(f"{name} {R['times'][name]:.3f}s");return v
def setup():
 if sys.version_info<(3,12):raise RuntimeError('Official GNM source requires Python 3.12+')
 if MODE=='gpu':
  R['hardware']['gpu']=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader'],text=True).strip()
 R['hardware']['cpu_model']=next((l for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),'unknown')
 # Preserve the accelerator-specific installed JAX/runtime. Install only missing deps and official API compatibility.
 required={'absl':'absl-py','etils':'etils','immutabledict':'immutabledict','importlib_resources':'importlib_resources','jaxtyping':'jaxtyping','imageio':'imageio','cv2':'opencv-python-headless','opt_einsum':'opt-einsum','rtree':'rtree','trimesh':'trimesh','tqdm':'tqdm','chex':'chex','einops':'einops','mediapy':'mediapy','optax':'optax>=0.2.4','pygltflib':'pygltflib','mitsuba':'mitsuba','ai_edge_litert':'ai-edge-litert==2.5.0','ml_dtypes':'ml-dtypes'}
 existing=[m for m in ('numpy','scipy','PIL','jax') if importlib.util.find_spec(m) is None]
 if existing:raise RuntimeError('Missing existing Kaggle core dependencies: '+','.join(existing))
 install=[v for k,v in required.items() if importlib.util.find_spec(k) is None]+['typeguard==2.13.3']
 R['install']=install;save()
 subprocess.run([sys.executable,'-m','pip','install','--disable-pip-version-check','--no-cache-dir',*install],check=True,timeout=900)
def acquire():
 commit='69a73d4e70c0daacdb2af9e71cc8e52260868781'
 with urllib.request.urlopen(f'https://api.github.com/repos/google/GNM/git/trees/{commit}?recursive=1',timeout=60) as f:tree=json.load(f)['tree']
 rows=[x for x in tree if x['type']=='blob' and (x['path']=='LICENSE' or x['path'].startswith('gnm/') and (x['path'].endswith('.py') and not ('_test' in x['path'] or '/demos/' in x['path'] or '/examples/' in x['path'] or '/tests/' in x['path']) or '/data/fitter/vertex_groups/' in x['path'] and x['path'].endswith('.npz') or '/data/landmarks/' in x['path'] and x['path'].endswith('.txt')))]
 def source(x):
  p=W/'source'/x['path'];r=fetch(f'https://raw.githubusercontent.com/google/GNM/{commit}/'+x['path'],p);b=p.read_bytes()
  assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==x['sha'];return [x['path'],x['sha'],r[1],r[2]]
 blobs=[
 ('https://huggingface.co/google/gnm-v4/resolve/8d61589a34a9d2edbaf29a36bf280421f3aab632/v4_0/gnm_head.npz','shape/gnm_head.npz','89bfb586614cf9baf7afbbe552877d6e96ea9d1877117fb8d01ebca0b0a2fc44'),
 ('https://huggingface.co/google/glr-v4/resolve/e7139c988ea7c1c6f0fc481fc0a5d7198f0f217a/v4_0/tflite/glr_head_small/model.tflite','glr/model.tflite','3bc19356b095dd4973e9781c771eb0838787f7dc5c3e1544b56c7670d01cb174'),
 ('https://huggingface.co/google/glr-v4/resolve/e7139c988ea7c1c6f0fc481fc0a5d7198f0f217a/v4_0/tflite/glr_head_small/metadata.json','glr/metadata.json',None),
 ('https://huggingface.co/google/gmr-v4/resolve/d035e2875e132e7b82924862c5e05974b041364c/v4_0/tflite/gmr_head/model.tflite','gmr/model.tflite','6ad55f8ce0404940b7ac1da758ec7a663f7b433de20f6d3146c41506ddf7e877'),
 ('https://huggingface.co/google/gmr-v4/resolve/d035e2875e132e7b82924862c5e05974b041364c/v4_0/tflite/gmr_head/metadata.json','gmr/metadata.json',None),
 ]
 # Run large model download concurrently with one bounded batch of source files.
 with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
  w=[ex.submit(fetch,url,W/'weights'/name,digest) for url,name,digest in blobs]
  s=[ex.submit(source,x) for x in rows]
  R['sourceCommit']=commit;R['sourceFiles']=[f.result() for f in s];R['weights']=[f.result() for f in w]
 save()
INPUTS=__INPUTS__
def images():
 from PIL import Image
 from io import BytesIO
 import numpy as np
 for r in INPUTS:
  src=W/(r['role']+'.mp4');fetch(r['url'],src,r['sha256'])
  f=subprocess.run(['ffmpeg','-v','error','-threads','1','-i',str(src),'-vf',f"select='eq(n,{r['frame']})'",'-frames:v','1','-f','image2pipe','-vcodec','png','-threads','1','-'],check=True,stdout=subprocess.PIPE).stdout
  im=Image.open(BytesIO(f)).convert('RGB').crop(tuple(r['crop'])).resize((448,448),Image.Resampling.BILINEAR)
  path=W/(r['role']+'.png');im.save(path)
  r['actualCropRGBSHA256']=hashlib.sha256(np.asarray(im).tobytes()).hexdigest();r['cloudCropRGBMatches']=r['actualCropRGBSHA256']==r['cloudCropRGBSHA256']
  r['actualCropPngSHA256']=sha(path)
  # Actual already-public character source rendered in the private output.
  im.save(OUT/(r['role']+'-input.png'))
 return INPUTS
def main():
 timed('dependencySetupSeconds',setup);timed('officialSourceModelDownloadSeconds',acquire);timed('inputPreparationSeconds',images)
 sys.path.insert(0,str(W/'source'));t=time.perf_counter()
 import numpy as np,jax,jax.numpy as jnp
 from gnm.prediction import gnm_loader
 from gnm.prediction.fitter import collection as collection_module,first_order_fitter,forward,parameters as parameters_module,sample_data_loader
 from gnm.prediction.fitter.losses import face_losses
 from gnm.prediction.fitter.processors import box as box_processor,gmr as gmr_processor,intrinsics,landmark_weights,landmarks as landmarks_processor,pnp_initializer
 from gnm.prediction.fitter.scenarios import collection_builder,presets,scenario
 from gnm.prediction.predictors import gmr,landmarks
 from gnm.prediction.predictors.detectors import iterative_detector
 from gnm.prediction.predictors.backends import tflite
 from gnm.shape import gnm_jax,gnm_numpy,gnm_landmarks
 from importlib.metadata import version
 from PIL import Image,ImageDraw
 R['times']['importsSeconds']=time.perf_counter()-t
 R['jaxDevices']=[str(x) for x in jax.devices()]
 assert (jax.default_backend()=='gpu')==(MODE=='gpu'),(jax.default_backend(),R['jaxDevices'])
 R['versions']={x:version(x) for x in ('jax','jaxlib','numpy','scipy','optax','ai-edge-litert','mitsuba','typeguard')}
 R['settings']={'predictionAccelerator':'cpu','predictionThreads':2,'jaxBackend':jax.default_backend(),'preset':'official single_image_preset, full 2000 steps','inputCondition':'one actual Pilot source: full-head ROI uses inverse official 1.2 expansion, same source/predictors/fitter; automatic detector diagnostic only'}
 save()
 opts=tflite.TFLiteOptions(accelerator='cpu',num_threads=2)
 lm=timed('glrSmallLoadSeconds',lambda:landmarks.LandmarkModel.from_custom_dir(W/'weights/glr',backend_options=opts))
 gm=timed('gmrLargeLoadSeconds',lambda:gmr.GMRModel.from_custom_dir(W/'weights/gmr',signature='inference_with_camera_to_image',backend_options=opts))
 n=timed('shapeLoadSeconds',lambda:gnm_numpy.GNM.from_custom_file(W/'weights/shape/gnm_head.npz'))
 gnm_loader.register_fitter_vertex_groups(n)
 j=timed('shapeDeviceConversionSeconds',lambda:jax.block_until_ready(gnm_jax.GNM.from_gnm(n)))
 lcfg=gnm_landmarks.load_landmarks(gnm_landmarks.GNMLandmarksType.HEAD_SPARSE_68)
 detector=iterative_detector.IterativeDetector(model=lm)
 forward_fn=lambda parameters,collection:forward.landmark_fitting_forward(gnm_jnp=j,parameters=parameters,collection=collection)
 fitter=first_order_fitter.FirstOrderFitter(stages=presets.single_image_preset(),forward_fn=forward_fn,losses=face_losses.build_face_loss(gnm_np=n),verbose=True)
 def ready(a):return jax.block_until_ready(a)
 for r in INPUTS:
  c={'role':r['role'],'frame':r['frame'],'cropRGBSHA256':r['actualCropRGBSHA256'],'cloudCropRGBMatches':r['cloudCropRGBMatches'],'stages':{}};R['cases'].append(c);save();log('CASE '+r['role'])
  try:
   sample=sample_data_loader.load_sample(str(W/(r['role']+'.png')))
   builder=collection_builder.CollectionBuilder.from_scenario(scenario.Scenario.SINGLE_PERSON_IMAGE,gnm_np=n,image_processor=sample.image_processor)
   collection=collection_module.Collection();params=parameters_module.FittingParameters()
   def stage(label,processor,co,pa):
    t=time.perf_counter();a,b=processor.process(co,pa);ready((a,b));c['stages'][label]=time.perf_counter()-t;save();log(f"{label} {c['stages'][label]:.3f}s");return a,b
   collection,params=stage('image',builder.processors[0],collection,params)
   try:
    ca,pa=stage('automaticBoxDiagnostic',box_processor.IndependentImageBoxProcessor(detector=detector),collection,params)
    c['automaticBoxMask']=np.asarray(ca.boxes.mask).astype(bool).tolist()
   except Exception as e:c['automaticBoxError']=repr(e)
   # Fixed manually registered face box; all arms use it even if detector succeeds.
   pts=np.array(list(r['points'].values()));a=pts.min(0);b=pts.max(0);width=b[0]-a[0];height=b[1]-a[1]
   # Invert the pinned GLR expansion 1.2 to obtain the original full
   # 448-square crop exactly in float32 (center=224, expanded size=448).
   # One actual box intervention; GMR receives the same revised bbox.
   edge=373.3333
   box=np.array([224-edge/2,224-edge/2,224+edge/2,224+edge/2],np.float32).reshape(1,1,1,4)
   vbox=box.reshape(4);center=vbox[:2]+(vbox[2:]-vbox[:2])/2
   side=np.float32(max(vbox[2:]-vbox[:2]));sq=np.array([side,side],np.float32)
   top=(center-sq/2).astype(np.float32);center=top+sq/2;sq=(sq*np.float32(1.2)).astype(np.float32);top=(center-sq/2).astype(np.float32)
   assert np.array_equal(sq,np.array([448.,448.],np.float32)) and np.array_equal(top,np.zeros(2,np.float32))
   c['registeredBoxXYXY']=vbox.tolist();c['verifiedGLRExpandedROI']={'size':sq.tolist(),'origin':top.tolist()}
   save()
   collection,params=stage('registeredBox',box_processor.ConstantBoxProcessor(boxes=box),collection,params)
   common=[('landmarks',landmarks_processor.DenseLandmarksProcessor(model=lm,refinement_steps=0))]
   common.extend((f'builder{i}',p) for i,p in enumerate(builder.processors[1:]))
   common.extend([('landmarkWeights',landmark_weights.OutOfFrameWeightsProcessor()),('intrinsics',intrinsics.IntrinsicsFromImageSizeProcessor()),('gmr',gmr_processor.GMRProcessor(model=gm,gnm_np=n)),('pnp',pnp_initializer.GNMPnPInitializer(gnm_np=n))])
   for lab,p in common:collection,params=stage(lab,p,collection,params)
   # Record actual dense predictor targets in private output for coordinate audit.
   targets=OUT/(r['role']+'-dense-targets.npz')
   np.savez_compressed(targets,points=np.asarray(collection.landmarks.points),mask=np.asarray(collection.landmarks.mask))
   c['denseTargetsSaved']={'sha256':sha(targets),'bytes':targets.stat().st_size}
   save()
   def read_fit(params,label):
    t=time.perf_counter();a=forward_fn(params,collection);ready(a);v=np.asarray(a.vertices)
    # Existing dense metric compares fitted geometry to predictor targets; manual sparse score is independent of GLR.
    p=np.asarray(a.landmarks_2d);gt=np.asarray(collection.landmarks.points)
    collerr=np.linalg.norm(p-gt,axis=-1);mask=np.asarray(collection.landmarks.mask,dtype=bool)
    sp=np.sum(v[...,lcfg.indices,:]*lcfg.weights[...,None],axis=-2)
    projected=np.asarray(a.camera.project(jnp.asarray(sp)))[0,0,0]
    manual=np.array([r['points'][k] for k in r['points']])
    sparse=np.array([np.mean(projected[r['sparseMap'][k]],axis=0) for k in r['points']])
    errs=np.linalg.norm(manual-sparse,axis=1)
    c[label]={'forwardSeconds':time.perf_counter()-t,'vertices':int(v.shape[-2]),'manualSparseMeanPx':float(errs.mean()),'manualSparseMaxPx':float(errs.max()),'glrMeanPx':float(collerr[mask].mean()) if mask.any() else None,'sparseProjected':sparse.tolist()}
    return a
   read_fit(params,'initialGmrPnp')
   collection,params=stage('official2000StepFit',fitter,collection,params)
   a=read_fit(params,'final')
   # Persist actual computed candidate and camera before optional renderer;
   # private kernel output only, not a public source asset.
   t=time.perf_counter()
   vg=np.asarray(a.vertices)[0,0,0]
   px=np.asarray(a.camera.project(a.vertices))[0,0,0]
   g=params.gnm
   artifact=OUT/(r['role']+'-fit-geometry.npz')
   np.savez_compressed(artifact,vertices=vg,triangles=np.asarray(n.triangles),projected=px,
                      identity=np.asarray(g.identity.value),expression=np.asarray(g.expression.value),
                      rotations=np.asarray(g.rotations.value),translation=np.asarray(g.translation.value))
   c['geometrySaved']={'sha256':sha(artifact),'bytes':artifact.stat().st_size,'seconds':time.perf_counter()-t}
   save()
   # Stock official renderer. Rendering is timed separately; preserve fitting even if renderer unavailable.
   try:
    t=time.perf_counter()
    from gnm.prediction.fitter.visualization import gnm_mesh
    import mediapy as media
    viz=gnm_mesh.GNMMeshVisualizer(gnm_np=n,rendering_kwargs={"texture": None})
    try:rendered=viz.visualize(collection,params)
    finally:viz.close()
    media.write_image(str(OUT/(r['role']+'-fit.png')),np.asarray(rendered[0,0,0]));c['renderSeconds']=time.perf_counter()-t
   except Exception as e:c['renderError']=repr(e);c['renderTraceback']=traceback.format_exc();log(c['renderTraceback'])
   # Source and actual initial/final projected landmark correspondence illustration.
   im=Image.open(OUT/(r['role']+'-input.png')).convert('RGB');d=ImageDraw.Draw(im)
   for k,x,y in zip(r['points'],c['initialGmrPnp']['sparseProjected'],c['final']['sparseProjected']):
    q=r['points'][k];d.ellipse((q[0]-3,q[1]-3,q[0]+3,q[1]+3),fill='cyan')
    d.line((*q,*x),fill='orange',width=1);d.line((*q,*y),fill='red',width=1)
   im.save(OUT/(r['role']+'-landmarks.png'))
   c['status']='fitted'
  except Exception as e:c['status']='failed';c['error']=repr(e);c['traceback']=traceback.format_exc();log(c['traceback'])
  save()
 R['status']='completed' if all(c['status']=='fitted' for c in R['cases']) else 'completed_with_failures'
 save()
try:
 main()
except Exception as e:
 R['status']='setup_or_runtime_failed';R['error']=repr(e);R['traceback']=traceback.format_exc();save();raise
