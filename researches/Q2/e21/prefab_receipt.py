"""Original source prefab metadata only; no alternate generated identity target inferred."""
from pathlib import Path
import zipfile,tarfile,re,hashlib,json
D=Path(__file__).resolve().parent;p=Path('${ANIMAKE_CC0_SOURCE_ROOT}/private/Sick_v1.1.zip')
with zipfile.ZipFile(p)as z,z.open(next(x for x in z.namelist()if x.endswith('.unitypackage')))as f,tarfile.open(fileobj=f,mode='r|gz')as t:
 ps={};a={}
 for m in t:
  if not m.isfile():continue
  k,_,n=m.name.partition('/')
  if n=='pathname':ps[k]=t.extractfile(m).read().decode(errors='replace')
  elif n=='asset'and 0<m.size<8e6:
   r=t.extractfile(m).read()
   if b'm_BlendShapeWeights' in r and (b'PrefabInstance:' in r or b'SkinnedMeshRenderer:' in r):a[k]=r
 rows=[]
 for k,r in a.items():
  name=ps.get(k,'')
  if not name.endswith(('/Sick.prefab','/Sick_Naked.prefab')):continue
  s=r.decode(errors='replace');ms=re.findall(r'propertyPath: m_BlendShapeWeights.Array.data\[(\d+)\]\s*\n\s*value: ([^\n]+)',s);rows.append({'path':name,'assetSHA':hashlib.sha256(r).hexdigest(),'indexedOverrideCount':len(ms),'nonzeroIndexedOverrideCount':sum(float(v)!=0 for i,v in ms),'actualBlendShapeWeightListMentions':len(re.findall('m_BlendShapeWeights:',s))})
assert len(rows)==2
(D/'results/prefab-identity-disposition.json').write_text(json.dumps({'actualSourcePrefabRows':rows,'scope':'No demonstrated distinct identity configuration; named curve scan and indexed override count do not prove absence of all possible prefab values. Actual original native stored endpoints used, not prefab character variants.'},indent=2,ensure_ascii=False))
print(rows)
