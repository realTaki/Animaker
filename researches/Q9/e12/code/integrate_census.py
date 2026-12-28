from source_census import *
from collections import defaultdict,Counter
import shutil
B=json.loads((O/'base-census.json').read_text())
rows=B['representative_character_records'];lookup={r['model']:r for r in rows}
qa_files=[Path(p) for p in json.loads(os.environ['ANIMAKE_HAIR_RECEIPTS'])]
def hair_metrics(n,v):
 co=v.get('combined',v.get('connectivity'))
 def extract(q):return {'V':q.get('V',q.get('vertices')),'vertex_masses':q.get('vertex_masses',q.get('vertex_components')),'edge_islands':q.get('edge_islands',q.get('edge_connected_face_components')),'boundary_edges':q.get('boundary_edges'),'nonmanifold_edges':q.get('nonmanifold_edges')}
 return {'T':v.get('hair_T',v.get('hair_triangles')),'selector':v['selector'],'raw':extract(co['raw']),'exact_position_weld':extract(co['exact']),'grid_1um':extract(co['grid_1um'])}
B['independent_hair_scalar_receipts']=[]
for p in qa_files:
 obj=json.loads(p.read_text());B['independent_hair_scalar_receipts'].append({'file':p.name,'source_directory':p.parent.name,'sha256':sha(p),'scope':'Independent hair semantic selector and exact-position connectivity; observed geometry masses, not hand-authored lock count.'})
 for k,v in obj.items():
  if k not in lookup:continue
  r=lookup[k];assert v['source_sha256']==r['source_sha256'];h=hair_metrics(k,v);assert h['T']==r['semantic_T']['hair']+r['semantic_T']['hair_mixed'];r['hair_connectivity']=h
def count_conn(P,T):
 def calc(I,vertices):
  edges=defaultdict(list)
  for i,f in enumerate(I):
   for a,b in zip(f,np.roll(f,-1)):edges[tuple(sorted((int(a),int(b))))].append(i)
  v=union_map(vertices,list(edges));pairs=[(f[0],i)for f in edges.values()for i in f[1:]];ff=union_map(len(I),pairs)
  return {'V':len(np.unique(I)),'vertex_masses':len(np.unique(v[np.unique(I)])),'edge_islands':len(np.unique(ff)),'boundary_edges':sum(len(a)==1 for a in edges.values()),'nonmanifold_edges':sum(len(a)>2 for a in edges.values())}
 _,I=np.unique(P,axis=0,return_inverse=True)
 W=I[T];return {'raw':calc(T,len(P)),'exact_position_weld':calc(W,int(I.max()+1))}
def fbx_nonzero(raw):
 f=FBX(raw);obs=f.tree('Objects').kids;O0={x.props[0]:x for x in obs if x.props and isinstance(x.props[0],int)}
 c=defaultdict(list)
 for n in f.tree('Connections').kids:
  if n.name=='C'and len(n.props)>=3 and isinstance(n.props[1],int)and isinstance(n.props[2],int):c[n.props[2]].append(n.props[1])
 nzero=0;head=0
 for g in obs:
  if g.name=='Deformer'and text(g.props[2])=='BlendShapeChannel':
   vals=[O0[k].value('Vertices')for k in c[g.props[0]]if k in O0 and O0[k].name=='Geometry'and text(O0[k].props[2])=='Shape']
   if any(v is not None and np.any(np.linalg.norm(v.reshape(-1,3),axis=1)>1e-8)for v in vals):nzero+=1
 textures=Counter()
 for x in obs:
  if x.name=='Texture':
   nm=x.value('FileName',x.value('RelativeFilename',b''))
   if isinstance(nm,bytes):nm=nm.decode('utf8','replace')
   textures[str(nm)]+=1
 return nzero,len(textures),len([x for x in obs if x.name=='Texture'])
patch=nested_fbx('Akane_1.1_patch.zip');sick=nested_fbx('Sick_v1.1.zip')
archive_sets={'Akane':'akane_ver1.0.zip','Sick':'Sick_v1.1.zip','SiroinoSotai':'SiroinoSotai_1.0.zip'}
rawmap={('Akane','PC 1.1'):[patch['PC_akane.fbx']],('Akane','F fallback 1.1'):[patch['F_akane.fbx']],('Akane','Q Quest 1.1'):[patch['Q_akane.fbx']],('Sick','full native FBX assembly'):[sick['Sick.fbx'],sick['Cloth.fbx']],('Sick','naked native FBX only'):[sick['Sick.fbx']],('SiroinoSotai','PC'):[arc_raw('SiroinoSotai_1.0.zip','SiroinoSotai_PC.fbx')],('SiroinoSotai','Mobile'):[arc_raw('SiroinoSotai_1.0.zip','SiroinoSotai_Mobile.fbx')]}
for r in rows+B['same_character_variants_excluded_from_stats']+B['body_only_excluded_from_stats']:
 key=(r['model'],r['variant'])
 if key not in rawmap:continue
 rr=rawmap[key];stats=[fbx_nonzero(q)for q in rr];r['native_nonzero_position_targets_per_mesh_node_sum']=sum(x[0]for x in stats);r['FBX_texture_objects']=sum(x[2]for x in stats);r['FBX_distinct_linked_texture_filenames_per_FBX_sum']=sum(x[1]for x in stats)
 with zipfile.ZipFile(D/'private'/archive_sets[r['model']])as z:
  im=[x for x in z.infolist()if x.filename.lower().endswith(('.png','.jpg','.jpeg','.webp'))];r['archive_raster_image_count_not_per_model']=len(im);r['archive_raster_image_bytes_not_per_model']=sum(x.file_size for x in im)
 if r in rows and r['model']in ('Akane','Sick'):
  dat=mesh_data(rr[0]);hp=[];ht=[];off=0;src=[]
  for nm,g in dat.items():
   if nm.lower().startswith('hair'):
    hp.append(g['P']);ht.append(g['T']+off);off+=len(g['P']);src.append({'source_mesh':nm,'T':len(g['T']),'source_V':len(g['P'])})
  P=np.vstack(hp);T=np.vstack(ht);assert len(T)==r['semantic_T']['hair'];r['hair_connectivity']={'T':len(T),'selector':'native explicit hair mesh objects (excludes animal ears and nonhair accessories)','source_mesh_partitions':src}|count_conn(P,T)
# Additional Karyl region count not semantically exact, do not substitute for whole head total.
K=json.loads(qa_files[0].read_text())['Karyl'];lookup['Karyl']['partial_head_region_T_from_QA']=K['head_subset_triangles'];lookup['Karyl']['partial_head_region_note']='QA region subset, not material-complete anatomical head; excluded from head stats.'
# Same VRoid template correlation: 4232T skin and 1696T mouth are shared allocators, not independent source topology claims.
for r in rows:
 s=r['semantic_T'];r['head_known_T']=sum(s[k]for k in ('face_skin','oral','optics','brow_lash_face_detail','ordinary_ear','head_mixed'))
 r['head_known_scope']='known anatomical and optical head assembly (includes joined neck/ears; excludes separately classified animal ears/hair/headwear)'
 if r['model']=='Karyl':r['head_known_scope']='lower bound (eye materials and isolated head/ear masses; largest head/upper body merged region unresolved)'
 r['head_complete_estimate_available']=r['model']!='Karyl'
 r['pure_hair_available']=s['hair']>0 and s['hair_mixed']==0
 r['unclassified_residual_ratio']=s['unclassified']/r['native_triangle_total']
 def quality(r):
  if r['model'] in ('Akane','Sick','GirlA_kemomimi'):return 'high native named meshes + inspected geometry; main skin includes attached collar where present'
  if r['source_class']=='VRoid template':return 'high explicit template material; category exact for declared original material, raster visibility not measured'
  if r['model']=='Lily-Neural4D':return 'medium head group geometry/labels; hair+beret inseparable; generator claim not validated'
  return 'partial named or verified materials only; residual retained, body/wardrobe totals lower bounds'
 r['semantic_confidence']=quality(r)
# Metrics over representative rows only. Median/range exact; no stats for missing domains.
def desc(x):
 a=np.array(x,float)
 if not len(a):return None
 return {'n':len(a),'median':float(np.median(a)),'min':float(a.min()),'max':float(a.max())}
def summary(group):
 return {'characters':len(group),'native_total_T':desc([r['native_triangle_total']for r in group]),'head_known_T':desc([r['head_known_T']for r in group if r['head_complete_estimate_available']]),'face_skin_T':desc([r['semantic_T']['face_skin']for r in group if r['semantic_T']['face_skin']>0]),'pure_hair_T':desc([r['semantic_T']['hair']for r in group if r['pure_hair_available']]),'hair_percent_of_total':desc([100*r['semantic_T']['hair']/r['native_triangle_total']for r in group if r['pure_hair_available']]),'hair_exact_vertex_masses':desc([r['hair_connectivity']['exact_position_weld']['vertex_masses']for r in group if r['pure_hair_available']]),'hair_exact_edge_islands':desc([r['hair_connectivity']['exact_position_weld']['edge_islands']for r in group if r['pure_hair_available']]),'body_skin_T_fully_classified_only':desc([r['semantic_T']['body_skin']for r in group if r['semantic_T']['unclassified']==0 and r['semantic_T']['body_skin']>0]),'clothing_T_fully_classified_only':desc([r['semantic_T']['clothing']for r in group if r['semantic_T']['unclassified']==0 and r['semantic_T']['clothing']>0]),'active_positive_skin_bones':desc([r['active_positive_skin_bones']for r in group if r.get('active_positive_skin_bones') is not None]),'native_nonzero_position_targets':desc([r['native_nonzero_position_targets_per_mesh_node_sum']for r in group if r.get('native_nonzero_position_targets_per_mesh_node_sum') is not None])}
B['descriptive_statistics']={'all_representative':summary(rows),'source_classes':{k:summary([r for r in rows if r['source_class']==k])for k in sorted({r['source_class']for r in rows})},'explicit_animal_appendage_roles':summary([r for r in rows if r['semantic_T']['animal_ears']+r['semantic_T']['tail']>0]),'other_or_unclassified_appendage_roles':summary([r for r in rows if r['semantic_T']['animal_ears']+r['semantic_T']['tail']==0])}
B['method_cautions']=['No population inference from convenience sample, no quality labels or GPU budget equivalency. Counts include all source triangles (hidden, alternate expressions, overlap), not active visible/optimized triangles.', 'VRoid template family 8 rows shares exact 4232T skin +1696T mouth allocation; two Miry models also share strongly similar hair connectivity per independent receipt, so sample rows not statistically independent.', 'Hair exact-position vertex-connected masses and edge islands are topology proxies; a connected cap/ponytail can represent several visual locks, separate front/back hair sheets can visually be one lock. No claim of authored/guided strand count.', 'Unknown residual always retained. Pure hair stats exclude Lily mixed 75598T hair+beret. Head stats exclude Karyl unresolved material. Full source counts are read, not guessed from site render or marketing.', 'No source mesh/texture arrays or restricted derivative outputs in this census. Braid read-only scalar only, Pee source-specific pixiv preset restrictions.']
(O/'reference-census.json').write_text(json.dumps(B,indent=2,ensure_ascii=False,default=lambda x:x.item()))
cols=['model','source_class','variant','native_triangle_total','source_bytes','source_FBX_bytes','head_known_T','head_complete_estimate_available']+cats+['hair_raw_vertex_masses','hair_exact_vertex_masses','hair_exact_edge_islands','mesh_nodes','materials','render_primitives','FBX_used_material_sections','images','textures','image_payload_bytes','FBX_texture_objects','archive_raster_image_count_not_per_model','archive_raster_image_bytes_not_per_model','max_UV_sets_per_primitive','UV_attribute_accessors_per_mesh_node','active_positive_skin_bones','skin_unique_declared_bones','VRM_humanoid_joints','native_shape_slots_per_mesh_node_sum','native_nonzero_position_targets_per_mesh_node_sum','VRM_expression_names','VRM_expression_groups_with_bindings','spring_chain_groups_nonempty','semantic_confidence']
with (O/'reference-census.csv').open('w',newline='')as f:
 w=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore');w.writeheader()
 for r in rows+B['same_character_variants_excluded_from_stats']+B['body_only_excluded_from_stats']:
  rr=r|r['semantic_T'];h=r.get('hair_connectivity')
  if h:rr|={'hair_raw_vertex_masses':h['raw']['vertex_masses'],'hair_exact_vertex_masses':h['exact_position_weld']['vertex_masses'],'hair_exact_edge_islands':h['exact_position_weld']['edge_islands']}
  w.writerow(rr)
print(json.dumps(B['descriptive_statistics'],indent=2))
