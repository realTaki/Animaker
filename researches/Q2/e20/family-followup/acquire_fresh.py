"""New original updated source clip acquisition. Writes only exact observed pixels to fitter directory."""
from pathlib import Path
import sys,zipfile,tarfile,re,json,hashlib,numpy as np
from PIL import Image
D=Path(__file__).resolve().parent;O=D.parent;sys.path.insert(0,str(O))
from model import Model,TRAIN
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
lock=json.loads((D/'source/fresh-source-lock.json').read_text());src=Path('${ANIMAKE_CC0_SOURCE_ROOT}/private/Akane_1.1_patch.zip');assert sha(src)==lock['archiveSHA'] and sha(D/'protocol-prospective.md')==lock['protocolSHA']
assert not (D/'observations/fresh-lock.json').exists()
m=Model();paths={};a={}
with zipfile.ZipFile(src)as z,z.open(z.namelist()[0])as f,tarfile.open(fileobj=f,mode='r|gz')as t:
 for p in t:
  if not p.isfile():continue
  k,_,n=p.name.partition('/')
  if n=='pathname':paths[k]=t.extractfile(p).read().decode(errors='replace')
  elif n=='asset' and 0<p.size<300000:
   raw=t.extractfile(p).read()
   if b'AnimationClip:'in raw and b'blendShape.'in raw:a[k]=raw
k=next(k for k,v in paths.items()if v==lock['selectedSourceMemberByFilename']);raw=a[k];s=raw.decode();ca=s.split('  m_FloatCurves:',1)[1].split('  m_PPtrCurves:',1)[0];weights={};roster=[]
for block in ca.split('  - serializedVersion: 2')[1:]:
 key=re.search(r'attribute: blendShape\.([^\r\n]+)',block)
 if not key:continue
 path=re.search(r'\n    path: ([^\r\n]+)',block).group(1);roster.append(path);times=re.findall(r'\btime: ([\d.eE+-]+)',block);vs=re.findall(r'\bvalue: ([\d.eE+-]+)',block);assert len(times)==len(vs)==1 and float(times[0])==0
 v=float(vs[0])/100
 if v!=0:assert key.group(1)in m.G['shapes'];assert key.group(1) not in weights;weights[key.group(1)]=v
assert set(roster)=={'Body'} and weights
P=m.P.copy()
for key,w in weights.items():P+=m.G['shapes'][key]*w
assert np.isfinite(P).all();np.save(D/'truth-private/case03-nativeP.npy',P);th={'actualSourceClipPath':paths[k],'actualSourceClipSHA':hashlib.sha256(raw).hexdigest(),'actualAuthorTrueNonzeroWeights':weights,'actualBoundPathRoster':sorted(set(roster)),'nativeTargetPSHA':sha(D/'truth-private/case03-nativeP.npy')}
(D/'truth-private/author-target.json').write_text(json.dumps(th,indent=2))
rows={}
for y in TRAIN:
 a=m.render(P,y);p=D/f'observations/case03-{y}-rgb.png';Image.fromarray(a['rgb']).save(p);rr={'rgbSHA':sha(p)}
 for k,v in a['masks'].items():
  p=D/f'observations/case03-{y}-{k}.png';Image.fromarray(v.astype(np.uint8)*255).save(p);rr[k]={'sha256':sha(p),'foregroundPixels':int(v.sum())}
 rows[str(y)]=rr
out={'case03':'actual original updated artist pose, train images only','sourceClipSHA':th['actualSourceClipSHA'],'actualSourceNativeFBXSHA':m.rawSHA,'freshSourceLockSHA':sha(D/'source/fresh-source-lock.json'),'sourceTrainingViews':rows,'privateTruthSHA':sha(D/'truth-private/author-target.json'),'sourceCamera':{str(y):m.camera(y).describe()for y in TRAIN}}
(D/'observations/fresh-lock.json').write_text(json.dumps(out,indent=2));print('fresh actual author source clip SHA',th['actualSourceClipSHA'],'train observation lock',sha(D/'observations/fresh-lock.json'))
