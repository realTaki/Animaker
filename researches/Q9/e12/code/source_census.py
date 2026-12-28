"""Private source-only character census. All part counts mutually exclusive, unset category = unclassified."""
from donor_probe import *
from pathlib import Path
import sys,io,math,csv
from PIL import Image
sys.path.insert(0,os.environ['ANIMAKE_QA_DIR'])
from posed_glb import PosedGLB
from topology_gate import GLB
O=D/'private/census';P0=json.loads((O/'provenance.json').read_text())
cats=['face_skin','oral','optics','brow_lash_face_detail','ordinary_ear','head_mixed','hair','hair_mixed','body_skin','clothing','accessory','animal_ears','tail','unclassified']
def counts():return {x:0 for x in cats}
def assign(name,mi,k,nm):
 # Never assign unidentified materials to a semantic class simply from total triangle counts.
 cl=P0[name][0]
 if cl=='VRoid template':
  if name=='Bunny-Motherpecker' and mi==15:return 'accessory','QA actual hairpin attribution despite hair atlas material name'
  N=nm.lower()
  if 'accessory_'in N:
   return ('animal_ears'if 'ear_'in N or 'ear_'in N.replace('rabbitear','ear')else 'tail'if 'tail_'in N else 'accessory','explicit VRoid accessory material')
  for w,c in [('facemouth','oral'),('eyeiris','optics'),('eyehighlight','optics'),('eyewhite','optics'),('face_00_skin','face_skin'),('facebrow','brow_lash_face_detail'),('faceeyeline','brow_lash_face_detail'),('faceeyelash','brow_lash_face_detail'),('_hair','hair'),('body_00_skin','body_skin'),('_cloth','clothing')]:
   if w in N:return c,'explicit VRoid material'
 if name=='GirlA_kemomimi':return 'unclassified','mixed atlas primitives; split by audited source components below'
 if name=='Carlotta':
  mp={22:'optics',23:'optics',24:'brow_lash_face_detail',25:'face_skin',26:'oral',27:'brow_lash_face_detail',28:'brow_lash_face_detail',29:'brow_lash_face_detail',30:'optics',31:'brow_lash_face_detail',1:'head_mixed',19:'hair',20:'hair',18:'body_skin',2:'clothing',4:'clothing',6:'clothing',11:'clothing',14:'clothing',15:'clothing',16:'clothing',17:'clothing',3:'accessory',5:'accessory',7:'accessory',8:'accessory',10:'accessory',12:'accessory',13:'accessory',21:'accessory'}
  return mp.get(mi,'unclassified'),'source semantic material; UP/Down mixed withheld'
 if name=='SilverWolf':
  mp={0:'hair',1:'clothing',2:'accessory',3:'clothing',7:'accessory',8:'accessory',11:'accessory',12:'accessory',13:'clothing',14:'clothing',16:'clothing',17:'clothing',19:'clothing',21:'accessory',23:'accessory',24:'accessory',25:'face_skin',26:'brow_lash_face_detail',27:'oral',28:'oral',29:'oral',30:'optics',31:'optics',32:'optics',33:'brow_lash_face_detail'}
  return mp.get(mi,'unclassified'),'source romanized material + verified hair board; ambiguous generic materials withheld'
 if name=='March7th':
  mp={1:'body_skin',3:'body_skin',4:'clothing',5:'clothing',6:'clothing',7:'clothing',9:'clothing',10:'clothing',11:'clothing',12:'clothing',13:'clothing',14:'accessory',15:'accessory',16:'accessory',17:'clothing',18:'accessory',19:'accessory',21:'hair',22:'oral',23:'oral',24:'brow_lash_face_detail',25:'optics',26:'optics',27:'optics',28:'face_skin',29:'brow_lash_face_detail'}
  return mp.get(mi,'unclassified'),'source name and world extent + verified hair board; mixed neck/collar/hand withheld'
 if name=='Karyl':
  return ({0:'accessory',1:'clothing',2:'clothing',3:'clothing',4:'hair',5:'optics',7:'optics'}.get(mi,'unclassified'),'actual private isolated material inspection: costume trim, garments, stockings, shoes, pure hair, ocular patches; body atlas mixed')
 if name=='Lily-Neural4D':
  if mi>=14:return 'hair_mixed','QA actual named Hair_mesh incl beret, not pure hair'
  if mi==0:return 'body_skin','named Body_Model_up/down same material, location excludes face'
  if mi in (11,12,13):return 'clothing','named down/up/underwear geometry groups; medium semantic confidence'
  if mi==1:return 'face_skin','generic material; large head-only extent; medium confidence'
  if 2<=mi<=10:return 'head_mixed','generic material, head-only extent; individual features not established'
 return 'unclassified','no confident semantics'
def make_meta(name,variant=False):
 return {'model':name,'variant':variant,'source_class':P0[name][0],'creator':P0[name][1],'catalog':P0[name][2],'permission_scope':P0[name][3]}
def top(P,T):
 # only scalar counted topology: exact source face mesh index partition, positional tolerance 0.1um
 C=components(P,T,False);CW=components(P,T,True)
 return {'raw_connected_components':len(C),'pos_weld_components':len(CW),'pos_weld_V':sum(x['uniqueV']for x in CW),'pos_weld_boundary_edges':sum(x['boundaryEdges']for x in CW),'pos_weld_nonmanifold_edges':sum(x['nonman']for x in CW),'largest_comp_T':CW[0]['tri'],'largest_comp_boundary_components':[{'V':n,'closed_cycle':cl}for n,cl,c,e in CW[0]['loops']]}
def vrm(p):
 name=p.stem;m=PosedGLB(p);j=m.doc;v=j.get('extensions',{}).get('VRM',{});meta=v.get('meta',{});R=make_meta(name)|{'source':str(p.relative_to(D/'private')),'source_sha256':sha(p),'source_bytes':p.stat().st_size,'generator':j['asset']['generator'],'embedded_author':meta.get('author'),'embedded_title':meta.get('title'),'mesh_datablocks':len(j['meshes']),'mesh_nodes':len({n for n,k,l,pr in m.surfaces()}),'skin_objects':len(j.get('skins',[])),'skin_unique_declared_bones':len({i for s in j.get('skins',[])for i in s['joints']}),'VRM_humanoid_joints':len(v.get('humanoid',{}).get('humanBones',[])),'materials':len(j.get('materials',[])),'images':len(j.get('images',[])),'textures':len(j.get('textures',[])),'animations':len(j.get('animations',[])),'VRM_expression_names':len(v.get('blendShapeMaster',{}).get('blendShapeGroups',[])),'VRM_expression_groups_with_bindings':sum(bool(x.get('binds')or x.get('materialValues'))for x in v.get('blendShapeMaster',{}).get('blendShapeGroups',[])),'spring_chain_groups_nonempty':sum(bool(g.get('bones'))for g in v.get('secondaryAnimation',{}).get('boneGroups',[])),'primitives':[],'semantic_T':counts()}
 IMG=[]
 for x in j.get('images',[]):
  if 'bufferView'in x:
   b=j['bufferViews'][x['bufferView']];s=b.get('byteOffset',0);n=b['byteLength'];raw=m.file.bin[s:s+n]
   try:
    with Image.open(io.BytesIO(raw))as im:dim=list(im.size)
   except Exception:dim=None
   IMG.append((n,dim))
 R['image_payload_bytes']=sum(n for n,dim in IMG);R['image_dimensions_histogram']={str(k):int(v)for k,v in collections.Counter(tuple(s)for n,s in IMG if s).items()}
 activeJ=set();group_targets={};positive_targets=collections.defaultdict(set);seen_position_access=set();seen_uv=set();face=[]
 for n,k,label,p0 in m.surfaces():
  mi=p0['material'];nm=j['materials'][mi].get('name','');a=p0['attributes'];P=m.array(a['POSITION']);T=m.triangles(label,p0);I=np.unique(T);assert len(I)>0
  category,reason=assign(name,mi,k,nm);rec={'node':label,'material_id':mi,'material_name':nm,'T':len(T),'used_V':len(I),'position_accessor_V':len(P),'UV_sets':[key for key in a if key.startswith('TEXCOORD_')],'category':category,'confidence_basis':reason}
  seen_position_access.add((n,a['POSITION']));seen_uv.update((n,t,a[t])for t in rec['UV_sets'])
  node=m.nodes[n]
  if 'skin'in node:
   s=j['skins'][node['skin']]
   for q in [x for x in a if x.startswith('JOINTS_')]:
    w=m.array(a[q.replace('JOINTS','WEIGHTS')])[I];J=m.array(a[q]).astype(int)[I]
    for ix in np.unique(J[w>1e-8]):activeJ.add(s['joints'][int(ix)])
  group_targets[n]=max(group_targets.get(n,0),len(p0.get('targets',[])))
  for i,t in enumerate(p0.get('targets',[])):
   if 'POSITION'in t and np.any(np.linalg.norm(m.array(t['POSITION'])[I],axis=1)>1e-8):positive_targets[n].add(i)
  if category=='face_skin':
   # Scalar-only topology on raw (authoring/accessor) positions, no source coordinate export.
   ix=np.full(len(P),-1);ix[I]=np.arange(len(I));rec['face_topology']=top(P[I],ix[T])
  R['semantic_T'][category]+=len(T);R['primitives'].append(rec)
 if name=='Karyl':
  prim6=next((n,k,l,a)for n,k,l,a in m.surfaces()if a['material']==6)
  q=next(x for x in m.parts() if x.name==prim6[2]);I=np.unique(q.triangles);ix=np.full(len(q.points),-1);ix[I]=np.arange(len(I));P=q.points[I];T=ix[q.triangles];C=components(P,T,True);spl=collections.Counter()
  for c in C:
   Q=P[c['rawVIndices']];lo=Q.min(0);hi=Q.max(0)
   cat='animal_ears'if lo[1]>1.45 else 'tail'if hi[2]>.25 and hi[1]<1.2 else 'ordinary_ear'if c['tri']==1284 and lo[1]>1.3 else 'head_mixed'if lo[1]>1.26 else 'body_skin'if hi[1]<1.10 else 'unclassified'
   spl[cat]+=c['tri']
  assert sum(spl.values())==24662 and spl['unclassified']==14884
  R['semantic_T']['unclassified']-=24662
  for cat,T0 in spl.items():R['semantic_T'][cat]+=T0
  R['category_split_note']='Privately visually inspected isolated 8 material surfaces. Body atlas #6 split by 0.1um positional connected masses and original source-specific spatial bounds; largest 14124T head/upper-body connected region plus small unclassified parts intentionally not split. Costume trim #0 accessory includes attached trim; separate ordinary/animal ears, tail and lower skin directly conservatively identified.'
  R['body_atlas_6_component_totals']=dict(spl)
 if name=='GirlA_kemomimi':
  # From exact earlier source inspection, explicit mixed-atlas disassembly.
  d=json.loads((D/'private/girla-source-audit.json').read_text())
  R['semantic_T']=counts()
  # Face mesh=main skin + explicitly visible optic/lip/brow/noseline; 32 eye-adjacent item class uncertain.
  R['semantic_T'].update(face_skin=2510,optics=296,oral=120,brow_lash_face_detail=96,accessory=32,animal_ears=2266,tail=320,body_skin=2780,clothing=3410)
  # other/hair material includes actual 4 small clothes bow components. Keep group as mixed until QA cross-check.
  R['semantic_T']['hair']=2345;R['semantic_T']['clothing']+=248;R['semantic_T']['unclassified']=0
  R['category_split_note']='Exact component source audit; face+neck+collar in skin; other hair atlas separated scarf 248T and 34T crown tuft in independent QA.'
  R['face_source_topology']=d['groups']['face']['components'][0]
 R['native_triangle_total']=sum(x['T']for x in R['primitives']);assert sum(R['semantic_T'].values())==R['native_triangle_total']
 R['render_primitives']=len(R['primitives']);R['source_position_accessor_V_per_mesh_node']=sum(j['accessors'][i]['count']for n,i in seen_position_access);R['used_primitive_V_sum']=sum(x['used_V']for x in R['primitives']);R['UV_attribute_accessors_per_mesh_node']=len(seen_uv);R['max_UV_sets_per_primitive']=max(len(x['UV_sets'])for x in R['primitives']);R['active_positive_skin_bones']=len(activeJ)
 R['native_shape_slots_per_mesh_node_sum']=sum(group_targets.values());R['native_nonzero_position_targets_per_mesh_node_sum']=sum(map(len,positive_targets.values()))
 return R
def arc_raw(zn,fn):
 return raw_zip(zn,fn)
def fbx_record(name,variant,raw,fn,semantic=None,extra_raw=None,extra_fn=None):
 dat,ar=inspect(raw,fn,False)
 arr=[dat];extra=None
 if extra_raw is not None:
  extra,_=inspect(extra_raw,extra_fn,False);arr.append(extra)
 R=make_meta(name,variant)|{'source':fn,'source_fbx_SHA256':dat['sha256'],'source_FBX_bytes':len(raw),'native_triangle_total':sum(d['triangle_sum']for d in arr),'mesh_datablocks':sum(d['mesh_count']for d in arr),'mesh_nodes':sum(d['mesh_count']for d in arr),'materials':len({s['name']for d in arr for s in d['materials']}),'skin_unique_declared_bones':len({b['name'] for d in arr for b in d['bone_models']}),'animations':sum(len(d['animation_stack_names'])for d in arr),'active_positive_skin_bones':len({j for d in arr for g in d['mesh_geometries']for s in g['skins']for c in s['cluster_members']if c['affected_vertices']>0 for j in c['joint']}),'UV_attribute_accessors_per_mesh_node':sum(len(g['UV'])for d in arr for g in d['mesh_geometries']),'max_UV_sets_per_primitive':max(len(g['UV'])for d in arr for g in d['mesh_geometries']),'native_shape_slots_per_mesh_node_sum':sum(b['count']for d in arr for g in d['mesh_geometries']for b in g['morphs']),'source_position_accessor_V_per_mesh_node':sum(g['vertices']for d in arr for g in d['mesh_geometries']),'semantic_T':counts(),'primitives':[]}
 # FBX has authored polygons and material splits, not GLB draw primitives. Count used material slots as a draw-section proxy.
 R['FBX_used_material_sections']=sum(max(1,sum(len(l['slots'])for l in g['material_layers']))for d in arr for g in d['mesh_geometries'])
 for d in arr:
  for g in d['mesh_geometries']:
   nm=g['model_names'][0];c='unclassified'
   if nm=='SiroinoSotai_PC' or name=='SiroinoSotai':c='body_skin'
   elif name=='Akane'and variant=='PC 1.1':
    c='head_mixed'if nm=='Body'else 'hair'if nm.startswith('Hair_')else 'animal_ears'if nm=='dog_ear'else 'accessory'if nm in ('C_hairpin','C_legring','C_seal')else 'clothing' if nm.startswith('C_')else 'unclassified'
   elif name=='Akane'and nm=='clothes':c='clothing'
   elif name=='Sick':
    c='head_mixed'if nm=='Body'else 'hair'if nm.startswith('Hair_')else 'accessory'if nm=='Horn'else 'clothing'if d is extra else c
   R['semantic_T'][c]+=g['triangles'];R['primitives'].append({'mesh_name':nm,'T':g['triangles'],'V':g['vertices'],'category':c,'UV_sets':len(g['UV']),'source_materials':g['model_materials'],'source_shape_slots':sum(b['count']for b in g['morphs'])})
 if name in ('Akane','Sick') and R['semantic_T']['head_mixed']:
  d=json.load(open(D/'private/donor-source-audit.json'))['donors'][name];S=R['semantic_T'];ft=d['main_shell']['tri'];ear=sum(x['tri']for x in d['ears']);oral=244 if name=='Akane'else 3112;S['face_skin']=ft;S['ordinary_ear']=ear;S['oral']=oral;S['head_mixed']-=ft+ear+oral;R['category_split_note']='Actual largest skin, separate ordinary ears, certain teeth+tongue by morph; remaining head-internal/optical alternatives counted as head_mixed.';R['face_source_topology']=d['main_shell'];R['head_active_morph_count']=d['head_total']['nonzero_morph_channels']
 if extra is not None:R['additional_FBX_SHA256']=extra['sha256'];R['source_assembly_note']='Sum of actual native main + separate clothing FBX; prefab visibility/optimizer not evaluated.'
 assert sum(R['semantic_T'].values())==R['native_triangle_total']
 return R
def nested_fbx(archive):
 with zipfile.ZipFile(D/'private'/archive)as z,z.open(next(k for k in z.namelist()if k.endswith('.unitypackage')))as f,tarfile.open(fileobj=f,mode='r|gz')as t:
  paths={};assets={}
  for a in t:
   if not a.isfile():continue
   k,_,n=a.name.partition('/')
   if n=='pathname'and a.size<8192:paths[k]=t.extractfile(a).read().decode('utf8','replace')
   if n=='asset'and a.size<25*2**20:
    bf=t.extractfile(a);h=bf.read(27)
    if h.startswith(b'Kaydara FBX Binary'):assets[k]=h+bf.read()
  return {Path(paths[k]).name:r for k,r in assets.items()if k in paths}
def nested_vrm_meta(archive):
 rr=[]
 with zipfile.ZipFile(D/'private'/archive)as z:
  for fn in z.namelist():
   if not fn.endswith('.vrm'):continue
   with z.open(fn)as f:
    h=f.read(20);info=struct.unpack('<4s4I',h);buf=f.read(info[3]);j=json.loads(buf);v=j['extensions'].get('VRM',{});hash=hashlib.sha256(h+buf)
    for q in iter(lambda:f.read(2**20),b''):hash.update(q)
   tr=sum(j['accessors'][p['indices']]['count']//3 for m in j['meshes']for p in m['primitives']);R=make_meta('Akane','embedded baked VRM: '+Path(fn).name)|{'source':fn,'source_sha256':hash.hexdigest(),'native_triangle_total':tr,'source_bytes':info[2],'mesh_datablocks':len(j['meshes']),'render_primitives':sum(len(m['primitives'])for m in j['meshes']),'materials':len(j['materials']),'images':len(j.get('images',[])),'textures':len(j.get('textures',[])),'skin_unique_declared_bones':len({k for s in j['skins']for k in s['joints']}),'VRM_humanoid_joints':len(v.get('humanoid',{}).get('humanBones',[])),'native_shape_slots_per_mesh_node_sum':sum(max(len(p.get('targets',[]))for p in m['primitives'])for m in j['meshes']),'VRM_expression_names':len(v['blendShapeMaster']['blendShapeGroups']),'VRM_expression_groups_with_bindings':sum(bool(x.get('binds')or x.get('materialValues'))for x in v['blendShapeMaster']['blendShapeGroups']),'semantic_T':counts(),'notes':'metadata-only baked variant; distinct from authoring PC; mixed atlas, no semantic assignment.'}
   R['semantic_T']['unclassified']=tr;rr.append(R)
 return rr
if __name__=='__main__':
 inputs=[D/'private'/name for name in json.loads((O/'input-order.json').read_text())]
 assert len(inputs)==18 and sum(p.stat().st_size for p in inputs)==1059762224
 files=[{'path':str(p.relative_to(D/'private')),'size':p.stat().st_size,'sha256':sha(p)}for p in inputs]
 main=[];variants=[];bodies=[]
 for p in inputs:
  if p.suffix!='.vrm':continue
  r=vrm(p);main.append(r);print(r['model'],r['native_triangle_total'],r['semantic_T'],flush=True)
 patch=nested_fbx('Akane_1.1_patch.zip')
 ak=fbx_record('Akane','PC 1.1',patch['PC_akane.fbx'],'Akane 1.1 patch / PC_akane.fbx');main.append(ak)
 for fn in ['F_akane.fbx','Q_akane.fbx']:
  variants.append(fbx_record('Akane','F fallback 1.1'if fn.startswith('F')else 'Q Quest 1.1',patch[fn],'Akane 1.1 patch / '+fn))
 variants+=nested_vrm_meta('akane_ver1.0.zip')
 sick=nested_fbx('Sick_v1.1.zip')
 assert hashlib.sha256(sick['Sick.fbx']).hexdigest()==hashlib.sha256(arc_raw('Sick_v1.1.zip','Sick.fbx')).hexdigest()
 si=fbx_record('Sick','full native FBX assembly',sick['Sick.fbx'],'Sick_v1.1.zip / Sick.fbx',extra_raw=sick['Cloth.fbx'],extra_fn='Sick UnityPackage / Cloth.fbx');main.append(si)
 variants.append(fbx_record('Sick','naked native FBX only',sick['Sick.fbx'],'Sick_v1.1.zip / Sick.fbx'))
 for v in ('PC','Mobile'):bodies.append(fbx_record('SiroinoSotai',v,arc_raw('SiroinoSotai_1.0.zip','SiroinoSotai_'+v+'.fbx'),'SiroinoSotai_'+v+'.fbx'))
 payload={'source_files':files,'representative_character_records':main,'same_character_variants_excluded_from_stats':variants,'body_only_excluded_from_stats':bodies,'definitions':{'native_triangle_total':'actual triangulated equivalent per native source mesh primitive/FBX authoring polygons; includes hidden/overlap, not dynamic optimized GPU count','face_skin':'carrier surface incl joined ears/neck if source mesh; no pretend separation','head_mixed':'known head/face domain with unresolved inner/optical component allocation','hair':'explicit hair geometry, excludes named headwear/accessories; mixed only separately','unclassified':'actual triangles retained in residual instead of inferred semantic assignment','morph_slots':'unique target index per rendered mesh node, summed over mesh nodes; not per primitive repeat; nonzero for used POSITION arrays where GLB read','bone_counts':'source unique skin joints, not humanoid mapping count; FBX uses source joint names','source_classes':'VRoid-correlated template, CC0 custom, game conversion, AI-generation claim not verified process; descriptive sample only','license':'Parent verified catalog 2026-12-28; embedded metadata also recorded, not IP ownership certification.'}}
 (O/'base-census.json').write_text(json.dumps(payload,indent=2,ensure_ascii=False,default=lambda x:x.item()))
 print('CHARACTERS',len(main),'variants',len(variants),'body-only',len(bodies),flush=True)
