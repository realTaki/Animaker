"""Inventory existing author identity-control usage only; no target pose weights or vertices emitted."""
from pathlib import Path
import hashlib,re,zipfile,tarfile,json
D=Path(__file__).resolve().parent;p=Path('${ANIMAKE_CC0_SOURCE_ROOT}/private/Sick_v1.1.zip')
keys=['Option_Contour_Wide','Option_Contour_Narrow','Option_Jaw_Long','Option_Jaw_Short','Option_Nose_Up','Option_Nose_Down','Eye_Size_Wide','Eye_Size_Narrow','Eye_Position_Up','Eye_Position_Down']
with zipfile.ZipFile(p)as z,z.open(next(x for x in z.namelist()if x.endswith('.unitypackage')))as f,tarfile.open(fileobj=f,mode='r|gz')as t:
 paths={};found={}
 for m in t:
  if not m.isfile():continue
  k,_,name=m.name.partition('/')
  if name=='pathname':paths[k]=t.extractfile(m).read().decode(errors='replace')
  elif name=='asset'and 0<m.size<8e6:
   raw=t.extractfile(m).read()
   if any(x.encode()in raw for x in keys)and (b'AnimationClip:'in raw or b'PrefabInstance:'in raw or b'SkinnedMeshRenderer:'in raw):
    s=raw.decode(errors='replace')
    hit=[x for x in keys if x in s];found[k]={'actualFileSHA':hashlib.sha256(raw).hexdigest(),'mentionedNativeIdentityKeys':hit,'animationClip':b'AnimationClip:'in raw}
 rows=[{'path':paths.get(k,'?'),**v}for k,v in found.items()]
 out={'authorOriginalArchiveSHA':hashlib.sha256(p.read_bytes()).hexdigest(),'nativeIdentityKeyNames':keys,'sourceFileReferences':rows,'scope':'file-level named identity-key presence only, no target keys values or mesh derivation; prefab serialized weights may be by index, no inference from absence'}
(D/'results/author-identity-presets.json').write_text(json.dumps(out,indent=2,ensure_ascii=False));print(json.dumps(rows,indent=1,ensure_ascii=False))
