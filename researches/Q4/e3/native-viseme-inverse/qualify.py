"""Read original source and creator VRC mouth mapping only; no fit or target choice by held truth."""
from pathlib import Path
import sys,hashlib,json,numpy as np,re,zipfile,tarfile
D=Path(__file__).resolve().parent;E20=Path('${ANIMAKE_HISTORICAL_E20_SOURCE}');sys.path.insert(0,str(E20))
from model import Model
m=Model();S=Path('${ANIMAKE_CC0_SOURCE_ROOT}/private');src=S/'Akane_1.1_patch.zip'
def read_prefab(path):
 with zipfile.ZipFile(path)as z,z.open(next(n for n in z.namelist()if n.endswith('.unitypackage')))as f,tarfile.open(fileobj=f,mode='r|gz')as t:
  paths={};assets={}
  for p in t:
   if not p.isfile():continue
   k,_,n=p.name.partition('/')
   if n=='pathname':paths[k]=t.extractfile(p).read().decode(errors='replace')
   elif n=='asset'and 0<p.size<6e6:
    raw=t.extractfile(p).read()
    if b'VisemeBlendShapes:'in raw:assets[k]=raw
  hit=next((k for k,v in paths.items()if v.endswith('/PC_Akane.prefab')and k in assets),None)
  if not hit:return None
  raw=assets[hit];s=raw.decode();block=s.split('VisemeBlendShapes:',1)[1].split('\n  unityVersion:',1)[0];keys=re.findall(r'\n  - ([^\r\n]+)',block);assert len(keys)==15
  return {'assetPath':paths[hit],'prefabSHA':hashlib.sha256(raw).hexdigest(),'visemeKeys':keys,'archiveSHA':hashlib.sha256(path.read_bytes()).hexdigest()}
p1=read_prefab(src);p0=read_prefab(S/'akane_ver1.0.zip');assert p0
if p1:assert p1['visemeKeys']==p0['visemeKeys']
p=p1 or p0;keys=p['visemeKeys'];r=[]
for k in keys:
 if k not in m.G['shapes']:r.append({'key':k,'present':False});continue
 d=m.G['shapes'][k];z=np.linalg.norm(d,axis=1);parts={}
 for i,c in enumerate(m.cc):
  s=z[c['rawVIndices']]
  if s.max()>1e-8:parts[str(i)]={'movedNativeVerts':int((s>1e-8).sum()),'maxDeltaMM':float(s.max()*1000)}
 active=np.flatnonzero(z>1e-8);r.append({'key':k,'present':True,'movedNativeVerts':len(active),'maxDeltaMM':float(z.max()*1000),'actualNonzeroComponentSupport':parts,'actualMovedBoundsM':None if not len(active)else [m.P[active].min(0).tolist(),m.P[active].max(0).tolist()]})
q={'originalCreatorSource':'https://booth.pm/ja/items/8861598 CC0 1.0 original asset, no SDK/shader','nativeFBXSHA':m.rawSHA,'sourceAtlasSHA':m.textureSHA,'actualPrefab1_0':p0,'actualPrefab1_1':p1,'actual15VisemeRoster':keys,'actualNativeSources':r,'actualWholeV':len(m.P),'actualWholeT':len(m.allF),'actualSelectedT':len(m.F),'actualSelectedV':len(np.unique(m.F))}
(D/'results/native-qualification.json').write_text(json.dumps(q,indent=2));print('prefab',p['prefabSHA'],'actual source roster',keys)
for a in r:print(a['key'],a.get('movedNativeVerts'),a.get('maxDeltaMM'),a.get('actualNonzeroComponentSupport'))
