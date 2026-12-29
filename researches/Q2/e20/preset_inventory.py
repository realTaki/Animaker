from pathlib import Path
import zipfile,tarfile,collections,re,json,hashlib
p=Path('${ANIMAKE_CC0_SOURCE_ROOT}/private/akane_ver1.0.zip')
with zipfile.ZipFile(p)as z,z.open(next(x for x in z.namelist()if x.endswith('.unitypackage')))as f,tarfile.open(fileobj=f,mode='r|gz')as t:
 paths={};a={}
 for m in t:
  if not m.isfile():continue
  k,_,name=m.name.partition('/')
  if name=='pathname':paths[k]=t.extractfile(m).read().decode(errors='replace')
  elif name=='asset' and 0<m.size<300000:
   raw=t.extractfile(m).read()
   if b'blendShape.' in raw and b'AnimationClip:'in raw:a[k]=raw
 print('actual animation clips',len(a))
 for k,raw in a.items():
  s=raw.decode(errors='replace');# inspect animation float curves only, not editor copies
  c=s.split('  m_FloatCurves:',1)[-1].split('  m_PPtrCurves:',1)[0]
  attrs=re.findall(r'attribute: blendShape\.([^\r\n]+)',c)
  desc=[]
  for block in c.split('  - serializedVersion: 2')[1:]:
   n=re.search(r'attribute: blendShape\.([^\r\n]+)',block)
   if n:
    vs=re.findall(r'\bvalue: ([\d.eE+-]+)',block);time=re.findall(r'\btime: ([\d.eE+-]+)',block)
    desc.append((n.group(1),time,vs))
  nonzero=[q for q in desc if any(float(v)!=0 for v in q[2])]
  if nonzero:print(paths.get(k),nonzero[:24])
