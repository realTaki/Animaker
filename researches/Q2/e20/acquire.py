"""Actual original author presets and source-observation acquisition. Only this and later evaluator read native preset weights/truth."""
from model import *
import tarfile,re,time
assert not (D/'observations/observation-lock.json').exists()
for p,h in json.loads((D/'source/source-lock.json').read_text()).items():assert sha(p)==h,p
m=Model()
src=S/'private/akane_ver1.0.zip'
with zipfile.ZipFile(src)as z,z.open(next(x for x in z.namelist()if x.endswith('.unitypackage')))as f,tarfile.open(fileobj=f,mode='r|gz')as t:
 paths={};clips={}
 for a in t:
  if not a.isfile():continue
  k,_,n=a.name.partition('/')
  if n=='pathname':paths[k]=t.extractfile(a).read().decode(errors='replace')
  elif n=='asset'and 0<a.size<300000:
   raw=t.extractfile(a).read()
   if b'AnimationClip:'in raw and b'blendShape.'in raw:clips[k]=raw
 targets=[('case01','F01_JITO.anim'),('case02','F02_smile.anim')]
 evidence={}
 for case,name in targets:
  k=next(k for k,v in paths.items()if v.endswith('/face/'+name));raw=clips[k];s=raw.decode('utf-8');c=s.split('  m_FloatCurves:',1)[1].split('  m_PPtrCurves:',1)[0];weights={};paths0=[]
  for block in c.split('  - serializedVersion: 2')[1:]:
   n=re.search(r'attribute: blendShape\.([^\r\n]+)',block)
   if not n:continue
   key=n.group(1);pt=re.search(r'\n    path: ([^\r\n]+)',block).group(1);times=re.findall(r'\btime: ([\d.eE+-]+)',block);vs=re.findall(r'\bvalue: ([\d.eE+-]+)',block)
   assert len(times)==1 and float(times[0])==0 and len(vs)==1
   v=float(vs[0])/100;paths0.append(pt)
   if v!=0:
    assert key in m.G['shapes'],(key,pt)
    assert key not in weights;weights[key]=v
  assert weights and set(weights)<=set(KEYS),(weights,paths0)
  P=m.P.copy()
  for n,w in weights.items():P+=m.G['shapes'][n]*w
  assert np.isfinite(P).all()
  np.save(D/f'truth-private/{case}-nativeP.npy',P)
  # Only target training PNGs and fixed source semantic mask images are available to fitter.
  for y in TRAIN:
   a=m.render(P,y);p=D/f'observations/{case}-{y}-rgb.png';Image.fromarray(a['rgb']).save(p)
   for n,v in a['masks'].items():Image.fromarray(v.astype(np.uint8)*255).save(D/f'observations/{case}-{y}-{n}.png')
  evidence[case]={'authorClipPath':paths[k],'authorClipSHA':sha_bytes(raw),'actualNonzeroAuthorWeights':weights,'actualBoundPathRoster':sorted(set(paths0)),'actualNativeP_SHA':sha(D/f'truth-private/{case}-nativeP.npy')}
  print(case,'authored clip verified',sha_bytes(raw)[:12],'actual mesh render train only',flush=True)
(D/'truth-private/author-targets.json').write_text(json.dumps(evidence,indent=2))
# Observation lock includes only measured raster paths and target-neutral fixed source camera metadata, no weights or hidden P.
rows={}
for case in ['case01','case02']:
 rows[case]={}
 for y in TRAIN:
  rows[case][str(y)]={n:{'sha256':sha(D/f'observations/{case}-{y}-{n}.png'),'foregroundPixels':int((np.asarray(Image.open(D/f'observations/{case}-{y}-{n}.png'))>0).sum())}for n in ('silhouette','lid','iris','brow','mouth','nose')}
  rows[case][str(y)]['rgbSHA']=sha(D/f'observations/{case}-{y}-rgb.png')
lock={'sourceOriginalNativeSHA':m.rawSHA,'sourceTextureSHA':m.textureSHA,'sameKnownNeutralCamera':{str(y):m.camera(y).describe()for y in TRAIN},'heldYaw':HELD,'nativeSourceSelectedT':len(m.F),'allOriginalFullHeadT':len(m.allF),'candidateKeyNames':KEYS,'observations':rows,'privateTruthSealedSHA':sha(D/'truth-private/author-targets.json'),'protocolSHA':sha(D/'protocol.md'),'note':'Opaque case IDs. Target visible labels oracle-quality from actual source native part rendering. Native author presets and 3D target arrays exist only in truth-private for future evaluation. No target held render yet.'}
(D/'observations/observation-lock.json').write_text(json.dumps(lock,indent=2));print('obs SHA',sha(D/'observations/observation-lock.json'),json.dumps(rows,indent=1),flush=True)
