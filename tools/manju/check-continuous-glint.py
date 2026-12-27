"""Actual old/new GLB continuous opaque pigment audit. Verify unchanged parent
geometry/attributes/poses, forty actual material/mesh replacements, true
parent distances and strict crossings even after splitting every triangle.
No source images are embedded or needed for this structural gate.
"""
import argparse,json,hashlib,sys,numpy as np
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('prior_glb',type=Path);p.add_argument('candidate_glb',type=Path);p.add_argument('prior_audit',type=Path);p.add_argument('candidate_audit',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
base=Path(__file__).resolve().parents[2]/'base';sys.path.insert(0,str(base/'qa'));sys.path.insert(0,str(base/'fitting'));from topology_gate import GLB;from strict_crossing_gate import exact;from tangent_relax import closest_triangle;from geometry_receipt import geometry_receipt
U=GLB(a.prior_glb);W=GLB(a.candidate_glb);D=json.load(open(a.prior_audit/'mesh-audit-input.json'));E=json.load(open(a.candidate_audit/'mesh-audit-input.json'));A=json.load(open(a.candidate_audit/'glint-pigment-audit.json'));assert len(A)==40 and D['P']==E['P']and D['F']==E['F']and D['names']==E['names'];assert (a.prior_audit/'head-geometry.json').read_bytes()==(a.candidate_audit/'head-geometry.json').read_bytes()and (a.prior_audit/'garment-geometry.json').read_bytes()==(a.candidate_audit/'garment-geometry.json').read_bytes()
def mesh_primitives(g):return {o['name']:g.doc['meshes'][o['mesh']]['primitives'][0]for o in g.doc['nodes']if 'mesh'in o}
old,new=mesh_primitives(U),mesh_primitives(W);assert old.keys()==new.keys();assert len(U.doc['nodes'])==len(W.doc['nodes'])
def transforms(g):return[(n.get('name'),n.get('translation'),n.get('rotation'),n.get('scale'),n.get('matrix'),n.get('children'))for n in g.doc['nodes']]
assert transforms(U)==transforms(W)
assert [n.get('extras')for n in U.doc['nodes']]==[n.get('extras')for n in W.doc['nodes']]
glint_names=sorted(k for k,q in old.items()if k.startswith('hair_detail_')and 'COLOR_0'not in q['attributes']and 'COLOR_0'in new[k]['attributes']);assert len(glint_names)==40

def attr(g,p):
 R={k:g.values(i)for k,i in p['attributes'].items()};
 if 'indices'in p:R['indices']=g.values(p['indices'])
 for j,t in enumerate(p.get('targets',[])):
  for k,i in t.items():R[(j,k)]=g.values(i)
 return R
for k in old:
 if k not in glint_names:
  assert attr(U,old[k])==attr(W,new[k]),k
  assert U.doc['materials'][old[k]['material']]==W.doc['materials'][new[k]['material']],k

def anim(g):return [(n.get('name'),[(g.values(s['input']),g.values(s['output']),s.get('interpolation','LINEAR'))for s in n['samplers']],[(v['sampler'],v['target'])for v in n['channels']])for n in g.doc.get('animations',[])]
assert anim(U)==anim(W)
def key(P,F,C):return hashlib.sha256(np.asarray(P,dtype='<f4').reshape(-1).tobytes()+np.asarray(F,dtype='<u4').reshape(-1).tobytes()+np.asarray(C,dtype='<f4').reshape(-1).tobytes()).hexdigest()
idx={key(r['P'],r['F'],r['C']):r for r in A};assert len(idx)==40;seen=set();out=[];actual=[]
for name in glint_names:
 x=U.sample(name,0);y=W.sample(name,0);v0=np.array(x['pos']);f0=np.array(x['idx']).reshape(-1,3);v=np.array(y['pos']);f=np.array(y['idx']).reshape(-1,3);q=new[name];assert 'indices'in q and 'targets'not in q
 c=np.asarray(W.values(q['attributes']['COLOR_0']),dtype='<f4').reshape(-1);assert len(c)==3*len(v) and np.isfinite(c).all() and c.min()>=0 and c.max()<=1
 m=W.doc['materials'][q['material']];assert m.get('alphaMode','OPAQUE')=='OPAQUE' and m.get('pbrMetallicRoughness',{}).get('baseColorFactor',[1,1,1,1])[3]==1 and 'baseColorTexture'not in m.get('pbrMetallicRoughness',{}) and 'KHR_materials_unlit'in m.get('extensions',{})
 k=key(v,f,c);assert k in idx and k not in seen,('Actual pigment audit mapping mismatch',name);seen.add(k);r=idx[k];i=r['parent'];par=np.array(E['P'][i])[np.array(E['F'][i])];T=v[f];area=np.linalg.norm(np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]),axis=1)/2;assert np.isfinite(v).all()and area.min()>1e-12 and len(np.unique(f))==len(v);j0=exact(v0,f0,np.ones(len(f0),bool));j=exact(v,f,np.ones(len(f),bool));soup=exact(T.reshape(-1,3),np.arange(3*len(T)).reshape(-1,3),np.ones(len(T),bool));assert not len(j)and not len(soup)
 d=np.array([np.linalg.norm(z-closest_triangle(z,par))for z in v]);assert d.max()<.00151 and not (d>.005).any();out.append(dict(node=name,parent=i,parent_name=r['name'],old_triangles=len(f0),new_vertices=len(v),new_triangles=len(f),old_strict=len(j0),new_indexed_strict=len(j),new_split_soup_strict=len(soup),max_parent_distance_H=float(d.max()),min_area=float(area.min()),opaque=True));actual.append((i,r['name'],v,f,c));print(name,r['name'],'old',len(j0),'new',len(j),'split',len(soup),flush=True)
assert len(seen)==40;actual.sort();receipt=geometry_receipt([dict(name=n,positions=v.reshape(-1).tolist(),indices=f.reshape(-1).tolist())for _,n,v,f,c in actual]);colors=b''.join(c.astype('<f4').tobytes()for _,_,_,_,c in actual)
assert receipt['sha256']=='ccee23e70a79eeefae47c5efc867dff4f42c92652e0b64223612c3e9b5da4182' and hashlib.sha256(colors).hexdigest()=='c78b7d2df904e23c1e6abb77ad34b656e0686c7a82c62403e022ac6ed82076d6','Actual selected browser pigment changed during export'
R={'asset_sha256':hashlib.sha256(W.raw).hexdigest(),'asset_bytes':len(W.raw),'prior_asset_sha256':hashlib.sha256(U.raw).hexdigest(),'old_attribute_count':sum(len(attr(U,p))for p in old.values()),'new_attribute_count':sum(len(attr(W,p))for p in new.values()),'changed_glints':40,'old_glint_triangles':sum(r['old_triangles']for r in out),'new_glint_vertices':sum(r['new_vertices']for r in out),'new_glint_triangles':sum(r['new_triangles']for r in out),'old_glint_strict':sum(r['old_strict']for r in out),'new_glint_strict':sum(r['new_indexed_strict']for r in out),'new_glint_soup_strict':sum(r['new_split_soup_strict']for r in out),'new_glint_max_parent_distance_H':max(r['max_parent_distance_H']for r in out),'new_glint_min_area':min(r['min_area']for r in out),'all_other_geometry_color_morph_animation_transforms_exact':True,'pigment_receipt':receipt,'color_sha256':hashlib.sha256(colors).hexdigest(),'color_bytes':len(colors),'records':out};a.out.write_text(json.dumps(R,indent=2));print({k:v for k,v in R.items()if k!='records'},flush=True)
