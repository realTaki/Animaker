"""Replace all 33 old active hair primitives on exact scoped Willow carrier.
Reuse native source skin/rest/body/head/cloth/animations exactly. New independent
editable paired closed sheets are source traced, with explicit static head weights.
"""
import hashlib,json,struct,sys,time
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent.parent
R=Path(__import__('os').path.expandvars('${ANIMAKE_REPO}'))
sys.path.insert(0,str(R/'base/qa'))
from posed_glb import PosedGLB
src=Path(__import__('os').path.expandvars('${ANIMAKE_WILLOW_REAR_RETURN_WORK}/candidate.glb'));raw=src.read_bytes()
assert hashlib.sha256(raw).hexdigest()=='549eb8e3bcee6380ee8da10526b2b31f848c51b4a78fb14ead35eb31e628aab1'
jl,jt=struct.unpack_from('<I4s',raw,12);doc=json.loads(raw[20:20+jl]);off=28+jl;assert raw[off-4:off]==b'BIN\0';buf=bytearray(raw[off:])
old=PosedGLB(src);hair_nodes={node for node,k,n,p in old.surfaces() if 85<=node<=117};assert len(hair_nodes)==33
old_scene=doc['scenes'][doc['scene']];assert all(i in old_scene['nodes']for i in hair_nodes)
scene=[i for i in old_scene['nodes']if i not in hair_nodes]
for i in hair_nodes:
 n=doc['nodes'][i];n.pop('mesh');n.pop('skin',None);n['extras']={'excluded_prior_active_groom':True}
def append(a,typ,target=None,minimum=False):
 a=np.ascontiguousarray(a);d=a.tobytes();pad=(-len(buf))%4;buf.extend(b'\0'*pad);offset=len(buf);buf.extend(d)
 vi=len(doc['bufferViews']);view={'buffer':0,'byteOffset':offset,'byteLength':len(d)}
 if target:view['target']=target
 doc['bufferViews'].append(view)
 n=1 if typ=='SCALAR'else a.shape[1]
 ac={'bufferView':vi,'componentType':{'<f4':5126,'<u4':5125,'<u2':5123,'|u1':5121}[a.dtype.str],'count':a.size//n,'type':typ}
 if minimum:ac.update(min=np.min(a.reshape(-1,n),0).astype(float).tolist(),max=np.max(a.reshape(-1,n),0).astype(float).tolist())
 ix=len(doc['accessors']);doc['accessors'].append(ac);return ix
def normals(P,F):
 f=P[F].astype(float);cr=np.cross(f[:,1]-f[:,0],f[:,2]-f[:,0]);N=np.zeros_like(P,dtype='f8')
 for i in range(3):np.add.at(N,F[:,i],cr)
 N/=np.maximum(np.linalg.norm(N,axis=1)[:,None],1e-30);assert np.isfinite(N).all()
 return N.astype('<f4')
newitems=json.loads((D/'run/new-hair-meshes-v2.json').read_text())
assert doc['nodes'][doc['skins'][0]['joints'][4]]['name']=='head_joint'
mat=len(doc['materials']);doc['materials'].append({'name':'Willow measured reference pigment | fixed rest color','pbrMetallicRoughness':{'baseColorFactor':[1,1,1,1],'metallicFactor':0,'roughnessFactor':.91},'extensions':{'KHR_materials_unlit':{}}})
doc['extensionsUsed']=list(dict.fromkeys(doc.get('extensionsUsed',[])+['KHR_materials_unlit']))
newnodes=[];t0=time.monotonic()
for j,it in enumerate(newitems):
 name='Willow hair v2 | '+it['name'];P=np.asarray(it['positions'],dtype='<f4');F=np.asarray(it['indices'],dtype='<u4');UV=np.asarray(it['uv'],dtype='<f4');CL=np.asarray(it['colors'],dtype='<f4');N=normals(P,F);n=len(P)
 J=np.zeros((n,4),dtype='<u2');J[:,0]=4;W=np.zeros((n,4),dtype='<f4');W[:,0]=1.
 attrs={'POSITION':append(P,'VEC3',34962,True),'NORMAL':append(N,'VEC3',34962),'TEXCOORD_0':append(UV,'VEC2',34962),'COLOR_0':append(CL,'VEC3',34962),'JOINTS_0':append(J,'VEC4',34962),'WEIGHTS_0':append(W,'VEC4',34962)}
 prim={'attributes':attrs,'indices':append(F,'SCALAR',34963),'material':mat}
 idx=len(doc['meshes']);doc['meshes'].append({'name':name,'primitives':[prim]})
 ni=len(doc['nodes']);newnodes.append(ni);doc['nodes'].append({'name':name,'mesh':idx,'skin':0,'extras':{'source':it['source'],'lock_id':j+1,'source_guide_rows':it['sourceGuideRows'],'adaptive_station_rows':it['adaptiveRows'],'editable_guide':'new measured paired rails','rig_owner':'head_joint','static_source_pigment':True}})
# Compact unreferenced old mesh documents, while preserving every retained buffer
# byte and accessor untouched. Original inactive legacy nodes retained if needed;
# old hair nodes no longer reference any mesh.
used=sorted({n['mesh']for n in doc['nodes']if 'mesh'in n});rem={x:i for i,x in enumerate(used)}
doc['meshes']=[doc['meshes'][i]for i in used]
for n in doc['nodes']:
 if 'mesh'in n:n['mesh']=rem[n['mesh']]
doc['scenes'][doc['scene']]['nodes']=scene+newnodes
doc['scenes'][doc['scene']]['name']='Willow practical round 2 | newly measured groom'
doc['asset']['generator']='Animake actual Willow role practical 2 — observed lock rail / canonical paired sheet'
doc['buffers']=[{'byteLength':len(buf)}];txt=json.dumps(doc,separators=(',',':')).encode();txt+=b' '*((-len(txt))%4);buf.extend(b'\0'*((-len(buf))%4))
out=D/'run/willow-r2-v2.glb';out.write_bytes(struct.pack('<4sII',b'glTF',2,28+len(txt)+len(buf))+struct.pack('<I4s',len(txt),b'JSON')+txt+struct.pack('<I4s',len(buf),b'BIN\0')+buf)
new=PosedGLB(out)
A={n:(node,k,p)for node,k,n,p in old.surfaces()if node not in hair_nodes};B={n:(node,k,p)for node,k,n,p in new.surfaces()if not n.startswith('Willow hair v2 | ')}
assert A.keys()==B.keys() and len(A)==48
checks=[]
for n,(node,k,p)in A.items():
 node2,k2,q=B[n]
 assert p==q,(n,'retained primitive descriptor changed')
 for a in (*p['attributes'].values(),p['indices']):
  assert np.array_equal(old.array(a),new.array(a)),(n,a)
 if 'material'in p:assert old.doc['materials'][p['material']]==new.doc['materials'][p['material']]
 checks.append(n)
 assert old.doc['nodes'][node]['skin']==new.doc['nodes'][node2]['skin']
assert old.doc['skins']==new.doc['skins'] and old.doc['animations']==new.doc['animations']
oldP={p.name:p for p in old.parts()};newP={p.name:p for p in new.parts()}
assert all(np.array_equal(oldP[n].points,newP[n].points)and np.array_equal(oldP[n].triangles,newP[n].triangles)for n in A)
T=sum(len(p.triangles)for p in newP.values())
hT=sum(len(p.triangles)for n,p in newP.items()if n.startswith('Willow hair v2 | '))
assert T==47520+hT and T<=60000
receipt={'old_carrier_sha256':hashlib.sha256(raw).hexdigest(),'new_candidate_sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'retained_active_components':len(checks),'retained_active_triangles':47520,'retained_attribute_and_material_equal':True,'retained_evaluated_position_index_equal':True,'original_skin_and_animation_descriptors_equal':True,'removed_old_active_hair_count':len(hair_nodes),'new_hair_count':len(newnodes),'new_hair_triangles':hT,'total_active_triangles':T,'new_skin_joint':doc['nodes'][doc['skins'][0]['joints'][4]]['name'],'elapsedSeconds':time.monotonic()-t0}
(D/'run/assembly-v2.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt,indent=2))
