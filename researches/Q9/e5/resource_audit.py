"""Post-freeze resource and unregistered world-surface diagnostic, not pose identity.
Uses the same actual GLBs and preregistered pose roster; no candidate change."""
import argparse,hashlib,io,json
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.spatial import cKDTree
from PIL import Image
from verify_native import GLB, save
def digest(x):return hashlib.sha256(x).hexdigest()
def image_inventory(g):
 out=[]
 for im in g.j.get('images',[]):
  b=g.buf(im['bufferView']);p=Image.open(io.BytesIO(b)).convert('RGBA');out.append({'name':im.get('name'),'mimeType':im.get('mimeType'),'bytes':len(b),'encoded_sha256':digest(b),'rgba_sha256':digest(p.tobytes()),'width_height':list(p.size)})
 return out
def material(g,k,images):
 if k is None:return None
 m=g.j['materials'][k];pbr=m.get('pbrMetallicRoughness',{});tx={}
 for name,val in pbr.items():
  if name.endswith('Texture'):
   t=g.j['textures'][val['index']];s=g.j['samplers'][t['sampler']] if 'sampler'in t else {};im=images[t['source']]
   tx[name]={'image_rgba_sha256':im['rgba_sha256'],'texCoord':val.get('texCoord',0),'wrapS':s.get('wrapS',10497),'wrapT':s.get('wrapT',10497),'minFilter':s.get('minFilter'),'magFilter':s.get('magFilter')}
 return {'name':m.get('name'),'baseColorFactor':pbr.get('baseColorFactor',[1,1,1,1]),'metallicFactor':pbr.get('metallicFactor',1),'roughnessFactor':pbr.get('roughnessFactor',1),'doubleSided':m.get('doubleSided',False),'alphaMode':m.get('alphaMode','OPAQUE'),'alphaCutoff':m.get('alphaCutoff',.5),'unlit':'KHR_materials_unlit'in m.get('extensions',{}),'textures':tx}
def near(a,b):
 e=np.concatenate([cKDTree(a).query(b)[0],cKDTree(b).query(a)[0]])*1000
 return {'point_count':len(e),'max_mm':float(e.max()),'rms_mm':float(np.sqrt(np.mean(e**2)))}
def main():
 p=argparse.ArgumentParser();p.add_argument('--native',type=Path,required=True);p.add_argument('--exported',type=Path,required=True);p.add_argument('--fidelity',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 A=GLB(a.native);B=GLB(a.exported);r=json.loads(a.fidelity.read_text());ia=image_inventory(A);ib=image_inventory(B)
 out={'scope':'postfreeze resource audit, same preregistered cameras/pose times; nearest distances are per semantic mesh diagnostic, NOT vertex identity','A_images':ia,'B_images':ib,'same_encoded_image_multiset':Counter(x['encoded_sha256'] for x in ia)==Counter(x['encoded_sha256']for x in ib),'same_decoded_rgba_multiset':Counter(x['rgba_sha256']for x in ia)==Counter(x['rgba_sha256']for x in ib),'A_skin_joints':[len(s['joints'])for s in A.j['skins']],'B_skin_joints':[len(s['joints'])for s in B.j['skins']],'parts':{},'nearest_diagnostic':{}}
 for an,bn in r['mesh_name_aliases'].items():
  i,j=A.meshes[an],B.meshes[bn]
  am=[material(A,pr.get('material'),ia)for pr in A.prm(i)];bm=[material(B,pr.get('material'),ib)for pr in B.prm(j)];m1=[{k:v for k,v in m.items() if k!='name'}for m in am];m2=[{k:v for k,v in m.items()if k!='name'}for m in bm]
  aa={k:A.j['accessors'][v]['type']for pr in A.prm(i)for k,v in pr['attributes'].items()};bb={k:B.j['accessors'][v]['type']for pr in B.prm(j)for k,v in pr['attributes'].items()}
  out['parts'][an]={'A_attributes':aa,'B_attributes':bb,'missing_source_attribute_names':sorted(set(aa)-set(bb)),'extra_exported_attribute_names':sorted(set(bb)-set(aa)),'A_materials':am,'B_materials':bm,'exact_material_semantics_without_name_or_image_encoding':m1==m2}
 for clip,times in [(None,[0])]+[(k,[x['source_seconds']for x in v['samples']])for k,v in r['clip_diagnostics'].items()if v['export_clip']]:
  key=clip or 'rest';out['nearest_diagnostic'][key]=[]
  for t in times:
   wa,ma=A.matrices(clip,t);wb,mb=B.matrices(r['clip_diagnostics'][clip]['export_clip'] if clip else None,t);d={}
   for an,bn in r['mesh_name_aliases'].items():
    pa,_=A.posed(A.meshes[an],wa,ma);pb,_=B.posed(B.meshes[bn],wb,mb);d[an]=near(pa,pb)
   out['nearest_diagnostic'][key].append({'seconds':t,'parts':d,'max_mm':max(x['max_mm']for x in d.values()),'max_part_rms_mm':max(x['rms_mm']for x in d.values())})
   print(key,t,out['nearest_diagnostic'][key][-1]['max_mm'],flush=True)
 save(a.output,out)
if __name__=='__main__':main()
