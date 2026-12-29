"""Inspect original authorized source package animation metadata only; no extracted asset files."""
import zipfile,tarfile,re,json,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent;src=Path('${ANIMAKE_CC0_SOURCE_ROOT}/private')
result={}
for archive in ('Sick_v1.1.zip','akane_ver1.0.zip','SiroinoSotai_1.0.zip'):
 path=src/archive
 with zipfile.ZipFile(path)as z:
  up=next(n for n in z.namelist()if n.endswith('.unitypackage'));names={};clips={};count=0
  with z.open(up)as zz,tarfile.open(fileobj=zz,mode='r|gz')as t:
   for m in t:
    if not m.isfile():continue
    gid,_,suffix=m.name.partition('/')
    if suffix=='pathname':
     f=t.extractfile(m);names[gid]=f.read().decode('utf8','replace').strip()
    elif suffix=='asset' and m.size<=3_000_000:
     f=t.extractfile(m);v=f.read();count+=1
     if not (v.startswith(b'%YAML')and b'AnimationClip:' in v[:300]):continue
     s=v.decode('utf8','replace')
     # Actual source-authored transform curves (not expressions, material toggles or controller).
     paths=re.findall(r'^\s*path: (.*)$',s,re.M)
     attrs=re.findall(r'^\s*attribute: (.*)$',s,re.M)
     bones=[q for q in paths if re.search(r'hip|leg|thigh|arm|knee|hand|foot|ankle|spine|skirt|cloth|pelvis',q,re.I)]
     transforms=[q for q in attrs if any(k in q for k in ['m_LocalRotation','m_LocalPosition','localEulerAnglesRaw','localEulerAnglesBaked','m_LocalScale'])]
     def sect(n):
      m=re.search(r'^  '+n+r':\s*(.*)$',s,re.M);return m.group(1)if m else None
     clips[gid]={'sha256':hashlib.sha256(v).hexdigest(),'bytes':len(v),'source_native_clip_name':sect('m_Name'),'rotation_curves_header':sect('m_RotationCurves'),'euler_curves_header':sect('m_EulerCurves'),'position_curves_header':sect('m_PositionCurves'),'scale_curves_header':sect('m_ScaleCurves'),'unique_bone_paths':sorted(set(bones)),'transform_attribute_count':len(transforms),'attribute_sample':sorted(set(attrs))[:15],'unique_paths_count':len(set(paths)),'native_m_StopTime':sect('m_StopTime')}
  out=[]
  for gid,r in clips.items():r['path']=names.get(gid,'unresolved');out.append(r)
  result[archive]={'unitypackage':up,'file_path_count':len(names),'scanned_eligible_serialized_asset_count':count,'actual_authored_animation_clip_count':len(out),'actual_clips':out}
  print(archive,'actual animation clips',len(out),'transform candidate',[(r['path'],r['native_m_StopTime'],len(r['unique_bone_paths']),r['transform_attribute_count'],r['rotation_curves_header'],r['euler_curves_header'])for r in out if r['transform_attribute_count']or r['unique_bone_paths']],flush=True)
(D/'actual-unity-motion-metadata.json').write_text(json.dumps(result,indent=2)+'\n')
