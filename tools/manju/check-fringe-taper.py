"""Actual shifted tapered fringe: unchanged baseline meshes, closed topology,
fixed root, monotonic taper, one fixed moving tip, real whole-assembly
contact test and binary standard-asset readback. Not all-layer clearance.
"""
import argparse,json,sys,hashlib,numpy as np
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('before',type=Path);p.add_argument('after',type=Path);p.add_argument('prior_glb',type=Path);p.add_argument('candidate_glb',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'base/qa'));from strict_crossing_gate import exact;from topology_gate import GLB
D=json.load(open(a.before/'mesh-audit-input.json'));E=json.load(open(a.after/'mesh-audit-input.json'));H=json.load(open(a.after/'head-geometry.json'));G=json.load(open(a.after/'garment-geometry.json'));assert (a.before/'head-geometry.json').read_bytes()==(a.after/'head-geometry.json').read_bytes() and (a.before/'garment-geometry.json').read_bytes()==(a.after/'garment-geometry.json').read_bytes();assert D['F']==E['F']and D['names']==E['names'];changed=[i for i,(x,y)in enumerate(zip(D['P'],E['P']))if x!=y];assert changed==[35] and D['names'][35]=='splayed far fringe';i=35
P=np.array(D['P'][i]);Q=np.array(E['P'][i]);F=np.array(D['F'][i],int);assert P.shape==Q.shape==(446,3);assert np.array_equal(P[:29*12],Q[:29*12])and np.array_equal(P[-2],Q[-2]);assert np.allclose(Q[-1]-P[-1],[-.03,-.013,.03],atol=1e-7);assert np.allclose(Q[-14:-2]-P[-14:-2],[-.03,-.013,.03],atol=1e-7)
m=(Q!=P).any(1);sel=m[F].any(1);assert int(m.sum())==97 and int(sel.sum())==204;new=Q[:-2].reshape(-1,12,3);old=P[:-2].reshape(-1,12,3);width=lambda row:np.linalg.svd(row-row.mean(0),compute_uv=False)[0]/6**.5;w0=[width(x)for x in old[29:37]];w1=[width(x)for x in new[29:37]];assert np.all(np.diff(w1)<0)
t0=P[F];t1=Q[F];n0=np.cross(t0[:,1]-t0[:,0],t0[:,2]-t0[:,0]);n1=np.cross(t1[:,1]-t1[:,0],t1[:,2]-t1[:,0]);area=np.linalg.norm(n1,axis=1);assert area.min()>1e-12;cos=np.sum(n0*n1,axis=1)/(np.linalg.norm(n0,axis=1)*area);assert np.all(np.isfinite(cos)) and cos.min()>0;assert not len(exact(Q,F,np.ones(len(F),bool)))
V=[];T=[];L=[];off=0;S=[]
for k,(v,f) in enumerate(zip(D['P']+[H['vertices']]+[g['P']for g in G],D['F']+[H['faces']]+[g['F']for g in G])):
 v=np.array(v);f=np.array(f,int);V.append(v);T.append(f+off);L.extend([k]*len(f));S.extend(m[f].any(1)if k==i else np.zeros(len(f),bool));off+=len(v)
X=np.concatenate(V);T=np.concatenate(T);L=np.array(L);S=np.array(S);Y=X.copy();off=sum(map(len,V[:i]));Y[off:off+len(Q)]=Q
for x in [X,Y]:assert len(exact(x,T,S))==0
A=GLB(a.prior_glb);B=GLB(a.candidate_glb)
def attrs(g):
 out={}
 for n in g.doc['nodes']:
  if 'mesh' not in n:continue
  p=g.doc['meshes'][n['mesh']]['primitives'][0]
  for k,i in p['attributes'].items():out[(n['name'],k)]=g.values(i)
  if 'indices'in p:out[(n['name'],'indices')]=g.values(p['indices'])
  for j,t in enumerate(p.get('targets',[])):
   for k,i in t.items():out[(n['name'],j,k)]=g.values(i)
 return out
u,v=attrs(A),attrs(B);assert u.keys()==v.keys();k=[k for k in u if u[k]!=v[k]];assert all(q[0].startswith(('hair_35_','hair_detail_'))for q in k);key='hair_35_splayed_far_fringe';assert u[(key,'indices')]==v[(key,'indices')] and u[(key,'TEXCOORD_0')]==v[(key,'TEXCOORD_0')]
for g,Z in [(A,P),(B,Q)]:
 r=g.sample(key,0);assert np.array_equal(np.array(r['pos'],'f4'),np.array(Z,'f4')) and np.array_equal(np.array(r['idx']).reshape(-1,3),F)
def anim(g):return[(q.get('name'),[(g.values(s['input']),g.values(s['output']),s.get('interpolation','LINEAR'))for s in q['samplers']],[(r['sampler'],r['target'])for r in q['channels']])for q in g.doc.get('animations',[])]
assert anim(A)==anim(B)
out={'actual_asset_sha256':hashlib.sha256(B.raw).hexdigest(),'actual_asset_bytes':len(B.raw),'physical_changed':changed,'changed_vertex_rows':int(m.sum()),'selected_faces':int(S.sum()),'assembly_triangles':len(T),'full_selected_old_crossings':0,'full_selected_new_crossings':0,'strict_self':0,'old_major_width_H':w0,'new_major_width_H':w1,'max_delta_H':float(np.linalg.norm(Q-P,axis=1).max()),'min_old_new_normal_dot':float(cos.min()),'min_area':float(area.min()/2),'portable_attribute_count':len(u),'portable_changed_attrs':k,'actual_animations_exact':True}
a.out.write_text(json.dumps(out,indent=2));print(out)
