"""GNM official LiteRT predictor-only paired device probe, same host, fixed inputs.
Source acquisition and input registration adapted from frozen existing full run
SHA256 6e79f5fc955ab6498cff27d63cfc8b618f963dd49655054a98755118b66f3161.
No model fit or Mitsuba. Standard NVIDIA hardware confirmation and strict
full-delegation required separately. No Kaggle submission from this script.
"""
import os,sys,time,json,hashlib,subprocess,urllib.request,concurrent.futures,traceback,resource,platform,importlib.util
from pathlib import Path
START=time.perf_counter()
MODE='gpu' # host only; predictor worker explicitly uses cpu or gpu
os.environ.update(JAX_PLATFORMS='cpu',XLA_PYTHON_CLIENT_PREALLOCATE='false',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',ABSL_MIN_LOG_LEVEL='0')
OUT=Path(os.environ.get('GNM_LITERT_OUT','/kaggle/working'))
W=Path(os.environ.get('GNM_LITERT_PREPARED','/tmp/animake-gnm-q2e8'))
R={'scope':'official predictor-only, fixed input pixels and ROI/intrinsics, no fitter/render','status':'started','cases':[],'times':{}}

def save():
 R['elapsedSeconds']=time.perf_counter()-START;R['peakRSSMiB']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
 p=OUT/'litert-probe-receipt.tmp';p.write_text(json.dumps(R,indent=2,allow_nan=False)+'\n');p.replace(OUT/'litert-probe-receipt.json')

def log(s):
 print(s,flush=True)

def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def fetch(url, dest, expect=None):
 dest.parent.mkdir(parents=True,exist_ok=True)
 if expect is not None and dest.is_file() and sha(dest)==expect:return [dest.name,expect,dest.stat().st_size]
 with urllib.request.urlopen(url,timeout=180) as f,dest.with_suffix('.part').open('wb') as g:
  while b:=f.read(1024*1024):g.write(b)
 p=dest.with_suffix('.part');got=sha(p)
 if expect is not None and got!=expect:raise ValueError(f"hash mismatch {dest.name} {got}")
 p.replace(dest);return [dest.name,got,dest.stat().st_size]

def timed(name,fn):
 t=time.perf_counter();v=fn();R['times'][name]=time.perf_counter()-t;save();log(f"{name} {R['times'][name]:.3f}s");return v

def setup():
 from importlib.metadata import version,PackageNotFoundError
 if sys.version_info<(3,12):raise RuntimeError('Official GNM source requires Python 3.12+')
 R['hardware']={'nvidia':shell(['nvidia-smi','--query-gpu=index,name,uuid,memory.total,driver_version','--format=csv,noheader']),
                'platform':platform.platform(),'cpu_count':os.cpu_count(),
                'vulkaninfo':shell(['vulkaninfo','--summary'])}
 required={'absl':'absl-py','etils':'etils','immutabledict':'immutabledict','importlib_resources':'importlib_resources','jaxtyping':'jaxtyping','cv2':'opencv-python-headless','ml_dtypes':'ml-dtypes'}
 existing=[m for m in ('numpy','scipy','PIL') if importlib.util.find_spec(m) is None]
 if existing:raise RuntimeError('Missing existing Kaggle core dependencies: '+','.join(existing))
 install=[v for k,v in required.items() if importlib.util.find_spec(k) is None]
 for name,pin in [('ai-edge-litert','2.5.0'),('typeguard','2.13.3')]:
  try:v=version(name)
  except PackageNotFoundError:v=None
  if v!=pin:install.append(f'{name}=={pin}')
 R['install']=install;save()
 if install:subprocess.run([sys.executable,'-m','pip','install','--disable-pip-version-check','--no-cache-dir',*install],check=True,timeout=900)

def acquire():
 commit='69a73d4e70c0daacdb2af9e71cc8e52260868781'
 with urllib.request.urlopen(f'https://api.github.com/repos/google/GNM/git/trees/{commit}?recursive=1',timeout=60) as f:tree=json.load(f)['tree']
 rows=[x for x in tree if x['type']=='blob' and (x['path']=='LICENSE' or x['path'].startswith('gnm/') and (x['path'].endswith('.py') and not ('_test' in x['path'] or '/demos/' in x['path'] or '/examples/' in x['path'] or '/tests/' in x['path']) or '/data/fitter/vertex_groups/' in x['path'] and x['path'].endswith('.npz') or '/data/landmarks/' in x['path'] and x['path'].endswith('.txt')))]
 def source(x):
  p=W/'source'/x['path'];r=fetch(f'https://raw.githubusercontent.com/google/GNM/{commit}/'+x['path'],p);b=p.read_bytes()
  assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==x['sha'];return [x['path'],x['sha'],r[1],r[2]]
 blobs=[
 ('https://huggingface.co/google/glr-v4/resolve/e7139c988ea7c1c6f0fc481fc0a5d7198f0f217a/v4_0/tflite/glr_head_small/model.tflite','glr/model.tflite','3bc19356b095dd4973e9781c771eb0838787f7dc5c3e1544b56c7670d01cb174'),
 ('https://huggingface.co/google/glr-v4/resolve/e7139c988ea7c1c6f0fc481fc0a5d7198f0f217a/v4_0/tflite/glr_head_small/metadata.json','glr/metadata.json',None),
 ('https://huggingface.co/google/gmr-v4/resolve/d035e2875e132e7b82924862c5e05974b041364c/v4_0/tflite/gmr_head/model.tflite','gmr/model.tflite','6ad55f8ce0404940b7ac1da758ec7a663f7b433de20f6d3146c41506ddf7e877'),
 ('https://huggingface.co/google/gmr-v4/resolve/d035e2875e132e7b82924862c5e05974b041364c/v4_0/tflite/gmr_head/metadata.json','gmr/metadata.json',None),
 ]
 # Run large model download concurrently with one bounded batch of source files.
 with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
  w=[ex.submit(fetch,url,W/'weights'/name,digest) for url,name,digest in blobs if not name.startswith('shape/')]
  s=[ex.submit(source,x) for x in rows]
  R['sourceCommit']=commit;R['sourceFiles']=[f.result() for f in s];R['weights']=[f.result() for f in w]
 save()
INPUTS=[{'role': 'pilot', 'input': 'pilot-001-crop.png', 'frame': 240, 'crop': [45, 90, 675, 720], 'yaw_nominal': 0, 'near': 'both', 'points': {'Louter': [137, 279], 'Linner': [197, 286], 'Lupper': [170, 269], 'Llower': [170, 303], 'Rinner': [255, 286], 'Router': [314, 278], 'Rupper': [286, 269], 'Rlower': [285, 303], 'nose': [226, 336], 'mouthL': [207, 375], 'mouthR': [246, 375], 'chin': [223, 425]}, 'split': 'fit', 'sha256': '4e2f21f6acc88930aeddd15087c9e84e1d57cdafe811f0010b77eac2f12e9fa6', 'registration_anchors': ['nose', 'chin', 'Louter', 'Linner', 'Rinner', 'Router'], 'url': 'https://raw.githubusercontent.com/realTaki/animake/fe217c372de406426ac25dd5c3dd2dda14643ed4/tasks/pilot/inputs/turntables/gemini-head-hair-bare-body.mp4', 'cloudCropRGBSHA256': '35e2904ce6418041abd5280ef327e5e42c7942fbbac1c805c8c126fdacd90299', 'sparseMap': {'Louter': [36], 'Linner': [39], 'Lupper': [37, 38], 'Llower': [40, 41], 'Rinner': [42], 'Router': [45], 'Rupper': [43, 44], 'Rlower': [46, 47], 'nose': [30], 'mouthL': [48], 'mouthR': [54], 'chin': [8]}}, {'role': 'manju', 'input': 'manju-001-crop.png', 'frame': 0, 'crop': [30, 55, 690, 715], 'yaw_nominal': 0, 'near': 'both', 'points': {'Louter': [113, 281], 'Linner': [189, 288], 'Lupper': [155, 274], 'Llower': [167, 313], 'Rinner': [252, 279], 'Router': [329, 260], 'Rupper': [292, 261], 'Rlower': [289, 301], 'nose': [219, 327], 'mouthL': [223, 363], 'mouthR': [233, 363], 'chin': [225, 406]}, 'split': 'fit', 'sha256': '3704afe9090198e4706e040338104d42416a4579e2a8ede9308501d397c630b6', 'registration_anchors': ['nose', 'chin', 'Louter', 'Linner', 'Rinner', 'Router'], 'url': 'https://raw.githubusercontent.com/realTaki/animake/fe217c372de406426ac25dd5c3dd2dda14643ed4/tasks/manju/inputs/turntables/gemini-bald-bust.mp4', 'cloudCropRGBSHA256': 'e9c4aa5c54f65d4a6b48896c4ae982b5dc2c89fcbdf44ebb6ffe94ec4c8a2eaa', 'sparseMap': {'Louter': [36], 'Linner': [39], 'Lupper': [37, 38], 'Llower': [40, 41], 'Rinner': [42], 'Router': [45], 'Rupper': [43, 44], 'Rlower': [46, 47], 'nose': [30], 'mouthL': [48], 'mouthR': [54], 'chin': [8]}}, {'role': 'willow', 'input': 'willow-001-crop.png', 'frame': 0, 'crop': [360, 0, 920, 560], 'yaw_nominal': 0, 'near': 'both', 'points': {'Louter': [111, 245], 'Linner': [185, 251], 'Lupper': [159, 227], 'Llower': [159, 281], 'Rinner': [263, 250], 'Router': [337, 245], 'Rupper': [290, 230], 'Rlower': [290, 281], 'nose': [225, 304], 'mouthL': [206, 343], 'mouthR': [245, 344], 'chin': [224, 410]}, 'split': 'fit', 'sha256': 'e35a9852a5c5b38eead09fa7ada526218c4e12640d0c537bf45fe7d053aaa66b', 'registration_anchors': ['nose', 'chin', 'Louter', 'Linner', 'Rinner', 'Router'], 'url': 'https://raw.githubusercontent.com/realTaki/animake/fe217c372de406426ac25dd5c3dd2dda14643ed4/tasks/willow/inputs/turntables/willow-gemini-turntable-silent.mp4', 'cloudCropRGBSHA256': '8d1be62ff0d3381862e797431e32e7e2b8bd106936a4c245def6d644b7c44eeb', 'sparseMap': {'Louter': [36], 'Linner': [39], 'Lupper': [37, 38], 'Llower': [40, 41], 'Rinner': [42], 'Router': [45], 'Rupper': [43, 44], 'Rlower': [46, 47], 'nose': [30], 'mouthL': [48], 'mouthR': [54], 'chin': [8]}}]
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

def shell(args):
 try:
  p=subprocess.run(args,text=True,capture_output=True,timeout=30)
  return {'returncode':p.returncode,'stdout':p.stdout,'stderr':p.stderr}
 except Exception as e:return {'error':repr(e)}

def child(kind,device):
 import numpy as np, re, statistics
 from PIL import Image
 from importlib.metadata import version
 sys.path.insert(0,str(W/'source'))
 from gnm.prediction.predictors import gmr,landmarks
 from gnm.prediction.predictors.backends import tflite
 from gnm.prediction.predictors.core import camera,rectangle
 report={'kind':kind,'device':device,'status':'started','pid':os.getpid(),
         'versions':{p:version(p) for p in ['ai-edge-litert','numpy','typeguard']},
         'cases':[],'fullNonCpuDelegation':False}
 report_path=OUT/f'{kind}-{device}.json'
 def checkpoint():
  report['peakRSSMiB']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
  report_path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
 model=None
 # Observe exactly what official preprocessing passed to the official backend.
 # No alteration of tensors, outputs, model files, or upstream source files.
 original=tflite.TFLiteBackend.__call__
 observed=[]
 def traced(self,inputs,*,signature):
  ih={k:{'sha256':hashlib.sha256(np.asarray(v).tobytes()).hexdigest(),
         'shape':list(np.asarray(v).shape),'dtype':str(np.asarray(v).dtype)} for k,v in sorted(inputs.items())}
  t=time.perf_counter();outputs=original(self,inputs,signature=signature);dt=time.perf_counter()-t
  observed.append({'seconds':dt,'signature':signature,'inputs':ih})
  return outputs
 tflite.TFLiteBackend.__call__=traced
 try:
  assert report['versions']['ai-edge-litert']=='2.5.0'
  opts=tflite.TFLiteOptions(accelerator=device,num_threads=2,enforce_f32=True)
  ctor=landmarks.LandmarkModel if kind=='glr' else gmr.GMRModel
  kwargs={} if kind=='glr' else {'signature':'inference_with_camera_to_image'}
  t=time.perf_counter();model=ctor.from_custom_dir(W/f'weights/{kind}',backend_options=opts,**kwargs)
  report['loadSeconds']=time.perf_counter()-t
  report['signature']=model.signature
  compiled=model.backend._compiled_model
  report['fullNonCpuDelegation']=bool(compiled.is_non_cpu_fully_accelerated())
  report['delegationMetrics']=compiled.get_delegation_metrics()
  report['fullDelegation']=bool(compiled.is_fully_accelerated())
  checkpoint()
  if device=='gpu' and not report['fullNonCpuDelegation']:raise RuntimeError('Not fully delegated')
  for r in INPUTS:
   im=np.array(Image.open(W/(r['role']+'.png')).convert('RGB'))
   ih=hashlib.sha256(im.tobytes()).hexdigest()
   if ih!=r['cloudCropRGBSHA256']:raise RuntimeError(f'Unmatched registered RGB crop {r["role"]}: {ih}')
   pts=np.asarray(list(r['points'].values()),dtype=np.float32);a=pts.min(0);b=pts.max(0)
   width,height=b-a
   tl=np.array([a[0]-.13*width,a[1]-.45*height],np.float32)
   br=np.array([b[0]+.13*width,b[1]+.05*height],np.float32)
   roi=model.roi_from_box(rectangle.Rectangle(top_left=tl,size=br-tl))
   intr=camera.PinholeIntrinsics.from_image_sizes([(im.shape[1],im.shape[0])]).crop([roi])
   arguments={} if kind=='glr' else {'camera_to_image':intr}
   # One first call, five measured warm calls on exactly the same registered
   # face ROI. Returned NumPy outputs synchronize the actual device.
   cold=None; warm=[]; backend=[]; output_hashes=[]; first_out=None; arrs=None; inputs=None
   for j in range(6):
    observed.clear()
    t=time.perf_counter();p=model.predict_from_rois([im],[roi],batch_size=1,**arguments);dt=time.perf_counter()-t
    if len(observed)!=1:raise RuntimeError(f'Expected 1 static-batch backend call, got {len(observed)}')
    if inputs is None:inputs=observed[0]['inputs']
    elif inputs!=observed[0]['inputs']:raise RuntimeError('Changed input tensors within arm')
    arrs=({'coordinatesPx':np.asarray(p.image_coordinates),'sigmasPx':np.asarray(p.image_sigmas)} if kind=='glr' else
          {name:np.asarray(getattr(p,name)) for name in ('identity','expression','rotations','translation')})
    arrs={k:v for k,v in arrs.items() if v.dtype!=object}
    if not arrs or any(not np.isfinite(v).all() for v in arrs.values()):raise RuntimeError('Nonfinite or missing outputs')
    output_hashes.append({k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in sorted(arrs.items())})
    if j==0:cold=dt;first_out={k:v.copy() for k,v in arrs.items()};first_backend=observed[0]['seconds']
    else:warm.append(dt);backend.append(observed[0]['seconds'])
   path=OUT/f'{kind}-{device}-{r["role"]}.npz';np.savez_compressed(path,**arrs)
   repeatmax={k:float(np.max(np.abs(arrs[k]-v))) for k,v in first_out.items()}
   report['cases'].append({'role':r['role'],'cropRGBSHA256':ih,'bboxXYXY':[*map(float,tl),*map(float,br)],
      'inputTensors':inputs,'firstSeconds':cold,'firstBackendSeconds':first_backend,'warmSeconds':warm,
      'warmBackendSeconds':backend,'medianWarmSeconds':statistics.median(warm),
      'medianWarmBackendSeconds':statistics.median(backend),'outputShapes':{k:list(v.shape) for k,v in arrs.items()},
      'outputHashes':output_hashes,'firstToLastMaxAbs':repeatmax,'outputNPZ':path.name,'outputSHA256':sha(path)})
   checkpoint()
  report['status']='completed'
 except Exception as e:
  report['status']='failed';report['error']=repr(e);report['traceback']=traceback.format_exc()
  print(report['traceback'],flush=True)
 finally:
  if model is not None:model.backend.close()
  checkpoint()

def parent():
 import threading,re
 import numpy as np
 OUT.mkdir(parents=True,exist_ok=True);W.mkdir(parents=True,exist_ok=True)
 timed('dependencySetupSeconds',setup);timed('officialSourceWeightDownloadSeconds',acquire);timed('inputPreparationSeconds',images)
 # Fail closed if source decode/resizing differs. Keep the full matched host
 # comparison fixed; separate GLR/GMR arms in fresh subprocesses.
 if not all(r['cloudCropRGBMatches'] for r in INPUTS):raise RuntimeError('At least one crop differs from frozen original RGB.')
 R['versionsAndInputs']={'roles':[{k:r[k] for k in ('role','frame','actualCropRGBSHA256','cloudCropRGBSHA256')} for r in INPUTS]}
 for kind in ('glr','gmr'):
  for device in ('cpu','gpu'):
   stop=threading.Event();samples=[]
   def monitor():
    while not stop.is_set():
     q=shell(['nvidia-smi','--query-gpu=index,name,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'])
     samples.append({'t':time.time(),'gpu':q});stop.wait(1.)
   th=threading.Thread(target=monitor,daemon=True);th.start()
   logpath=OUT/f'{kind}-{device}.log'
   t=time.perf_counter()
   try:
    with logpath.open('wb') as f:
     c=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker',kind,device],stdout=f,stderr=subprocess.STDOUT,timeout=300 if kind=='glr' else 600)
    result={'returncode':c.returncode}
   except subprocess.TimeoutExpired:
    result={'timeoutSeconds':300 if kind=='glr' else 600}
   finally:stop.set();th.join(timeout=35)
   logs=logpath.read_text(errors='replace')
   selected=[line for line in logs.splitlines() if 'selected adapter:' in line.lower()]
   # Actual selected adapter, not an enumerated/available GPU alone.
   nvidia=bool(selected) and all('nvidia' in l.lower() and not any(x in l.lower() for x in ('software','llvmpipe','swiftshader')) for l in selected)
   receiptpath=OUT/f'{kind}-{device}.json'
   worker=json.loads(receiptpath.read_text()) if receiptpath.exists() else {}
   peak={}
   for s in samples:
    for line in s['gpu'].get('stdout','').splitlines():
     fields=[x.strip() for x in line.split(',')]
     try:
      idx,name,uuid,mem,util=fields
      p=peak.setdefault(uuid,{'name':name,'firstMiB':float(mem),'peakMiB':float(mem),'peakUtilPct':float(util)})
      p['peakMiB']=max(p['peakMiB'],float(mem));p['peakUtilPct']=max(p['peakUtilPct'],float(util))
     except (ValueError,TypeError):continue
   for p in peak.values():p['peakMinusInitialMiB']=p['peakMiB']-p['firstMiB']
   gpu_confirmed=device=='gpu' and worker.get('status')=='completed' and worker.get('fullNonCpuDelegation') and nvidia and any(p['peakMinusInitialMiB']>0 for p in peak.values())
   R['cases'].append({'kind':kind,'device':device,**result,'wallSeconds':time.perf_counter()-t,'worker':worker,
      'logSHA256':sha(logpath),'selectedAdapterLines':selected,'gpuHardwareConfirmed':bool(gpu_confirmed),'gpuMonitorSamples':len(samples),'gpuMemoryUtil':peak})
   save()
 # Independent predictor-scoped parity. No GNM surface or artwork gate.
 R['comparison']={}
 for kind in ('glr','gmr'):
  arms={x['device']:x for x in R['cases'] if x['kind']==kind};A=arms['cpu']['worker'];B=arms['gpu']['worker']
  if A.get('status')!='completed' or B.get('status')!='completed':
   R['comparison'][kind]={'status':'one_or_both_failed'};continue
  rows=[]
  for a,b in zip(A['cases'],B['cases'],strict=True):
   matched=a['role']==b['role'] and a['inputTensors']==b['inputTensors']
   if not matched:rows.append({'role':a['role'],'inputMatched':False});continue
   row={'role':a['role'],'inputMatched':True,'cpuOverGpuWarmSpeedup':a['medianWarmSeconds']/b['medianWarmSeconds'],
      'cpuOverGpuBackendWarmSpeedup':a['medianWarmBackendSeconds']/b['medianWarmBackendSeconds'],'outputs':{}}
   with np.load(OUT/a['outputNPZ'],allow_pickle=False) as p,np.load(OUT/b['outputNPZ'],allow_pickle=False) as q:
    if set(p.files)!=set(q.files):raise RuntimeError('Output keys differ')
    for k in p.files:
     u=p[k].astype(np.float64);v=q[k].astype(np.float64)
     if u.shape!=v.shape:raise RuntimeError('Output shapes differ')
     d=np.abs(u-v)
     row['outputs'][k]={'meanAbs':float(d.mean()),'rmse':float(np.sqrt((d*d).mean())),'maxAbs':float(d.max()),
         'allclose1PercentPlus0p01':bool(np.allclose(u,v,rtol=.01,atol=.01))}
     if k=='coordinatesPx':
      ep=np.linalg.norm(u-v,axis=-1);row['landmarkParity']={'meanPx':float(ep.mean()),'maxPx':float(ep.max()),'pass':bool(ep.mean()<=.5 and ep.max()<=2.)}
   rows.append(row)
  R['comparison'][kind]={'status':'completed','gpuHardwareConfirmed':arms['gpu']['gpuHardwareConfirmed'],'rows':rows}
 R['status']='completed';save()

if __name__=='__main__':
 if len(sys.argv)==4 and sys.argv[1]=='--worker':
  child(sys.argv[2],sys.argv[3])
 else:
  try:parent()
  except Exception as e:
   R['status']='setup_or_runtime_failed';R['error']=repr(e);R['traceback']=traceback.format_exc();OUT.mkdir(parents=True,exist_ok=True);save();raise
