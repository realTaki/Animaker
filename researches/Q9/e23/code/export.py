from pathlib import Path
import os
import sys,json,hashlib,struct,copy
import numpy as np
R=Path(os.environ['ANIMAKE_REPO']).resolve();sys.path.insert(0,str(R/'base/qa'));from posed_glb import PosedGLB
D=Path(__file__).resolve().parent;PRE=Path(os.environ['ANIMAKE_LOD_PRIVATE_QUALIFICATION']).resolve();SOURCE=Path(os.environ['ANIMAKE_AKANE_VRM']).resolve();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();assert sha(SOURCE)=='68e1b0b1393af9010762dcea2aaa037a92cc4bb6e1c501b8929e45aa99db4409';m=PosedGLB(SOURCE);q=np.load(PRE/'private-native-hair.npz');srcprim=next((n,j,p)for n,j,name,p in m.surfaces()if name=='Body/1');node,prim,orig=srcprim;mesh=m.nodes[node]['mesh'];types={5126:'<f4',5123:'<u2',5125:'<u4',5121:'u1'};out={}
for k in 'AB':
 sel=np.load(D/f'candidate-private/{k}-selection.npz');F=sel['F'];survivor,inv=np.unique(F,return_inverse=True);source_index=q['source_raw_index'][survivor];f=inv.reshape(-1,3);doc=copy.deepcopy(m.doc);d=doc['meshes'][mesh]['primitives'][prim];buff=bytearray(m.file.bin);start=len(buff);attrs={};attrbytes=0
 def add(x,ctype,kind,target,mm=False):
  global attrbytes
  x=np.ascontiguousarray(x,dtype=types[ctype]);buff.extend(b'\0'*(-len(buff)%4));v=len(doc['bufferViews']);doc['bufferViews'].append({'buffer':0,'byteOffset':len(buff),'byteLength':x.nbytes,'target':target});buff.extend(x.tobytes());i=len(doc['accessors']);a={'bufferView':v,'componentType':ctype,'count':len(x),'type':kind,'normalized':False}
  if mm:a.update({'min':x.min(0).tolist(),'max':x.max(0).tolist()})
  doc['accessors'].append(a);return i,x.nbytes
 for name,i in orig['attributes'].items():
  ac=m.doc['accessors'][i];a,nb=add(m.array(i)[source_index],ac['componentType'],ac['type'],34962,name=='POSITION');attrs[name]=a;attrbytes+=nb
 d['attributes']=attrs;ii,nb=add(f.astype('<u2').ravel(),5123,'SCALAR',34963);d['indices']=ii;indexbytes=nb
 assert all(not np.any(m.array(a)[source_index])for t in orig['targets']for a in t.values())
 # Exact native inherited zero morph attributes are represented as an implicit zero accessor (no duplicate data payload).
 z=len(doc['accessors']);doc['accessors'].append({'componentType':5126,'count':len(survivor),'type':'VEC3','normalized':False,'min':[0,0,0],'max':[0,0,0]});d['targets']=[{a:z for a in t}for t in orig['targets']]
 buff.extend(b'\0'*(-len(buff)%4));doc['buffers'][0]['byteLength']=len(buff);js=json.dumps(doc,separators=(',',':')).encode();js+=b' '*(-len(js)%4);p=D/f'candidate-private/{k}-native.glb';p.write_bytes(struct.pack('<4sII',b'glTF',2,28+len(js)+len(buff))+struct.pack('<I4s',len(js),b'JSON')+js+struct.pack('<I4s',len(buff),b'BIN\0')+buff)
 np.savez_compressed(D/f'candidate-private/{k}-native-map.npz',survivor_raw_local=survivor,source_native_index=source_index,compact_F=f,source_face_ids=sel['source_face_ids'])
 m2=PosedGLB(p);new=next(x for n,j,nm,x in m2.surfaces()if nm=='Body/1');assert np.array_equal(m2.triangles('Body/1',new),f);assert new['material']==orig['material'] and len(new['targets'])==len(orig['targets'])
 for name,i in orig['attributes'].items():assert np.array_equal(m2.array(new['attributes'][name]),m.array(i)[source_index]),name
 for i,t in enumerate(orig['targets']):
  for name,a in t.items():assert np.array_equal(m2.array(new['targets'][i][name]),m.array(a)[source_index])
 for n,j,nm,x in m.surfaces():
  if nm!='Body/1':assert m2.doc['meshes'][m.nodes[n]['mesh']]['primitives'][j]==x
 assert doc['skins']==m.doc['skins'] and doc['nodes']==m.doc['nodes'] and doc['materials']==m.doc['materials'] and doc['extensions']==m.doc['extensions'];assert bytes(m2.file.bin[:start])==bytes(m.file.bin)
 orig_n=len(q['source_raw_index']);orig_attr_per=0
 for a in orig['attributes'].values():
  ac=m.doc['accessors'][a];orig_attr_per+=np.dtype(types[ac['componentType']]).itemsize*int(ac['type'][-1])
 # Original logical hair attr/index payload (not isolated source actual file bytes), assess like-for-like compact candidate. 
 origidx=m.doc['accessors'][orig['indices']]['componentType'];orig_logical=orig_n*orig_attr_per+len(q['F'])*3*np.dtype(types[origidx]).itemsize
 out[k]={'native_glb_sha256':sha(p),'raw_survivor_map_sha256':sha(D/f'candidate-private/{k}-native-map.npz'),'native_actual_T':len(f),'native_actual_V':len(survivor),'actual_native_attrs':list(attrs),'native_skin_joint_count':len(m2.doc['skins'][m.nodes[node]['skin']]['joints']),'morph_target_count':len(new['targets']),'native_actual_attr_bytes':attrbytes,'native_actual_index_bytes':indexbytes,'original_logical_hair_payload_bytes':orig_logical,'compact_hair_payload_bytes':attrbytes+indexbytes,'source_full_GLB_bytes':SOURCE.stat().st_size,'candidate_full_GLB_bytes':p.stat().st_size,'all_survivor_raw_attributes_exact':True,'all_nonhair_original_primitives_material_skin_nodes_vrm_extensions_exact':True,'all_zero_morph_channels_exact':True}
(D/'export-receipt.json').write_text(json.dumps(out,indent=2));print(out)
