"""Audit actual connected R75 fixed crown against the frozen R74 physical
assembly and standard portable assets. A face is selected if ANY of its true
vertices changed; both before and after use the same selected face mask.
Zero head and cloth contacts on those faces preserve existing exact contact
sets on the unchanged faces. All layer pair additions/removals are kept.
Coplanar/tangent/continuously animated contact is outside this strict gate.
"""
import argparse,json,sys,hashlib,subprocess,numpy as np
from pathlib import Path
from collections import Counter
p=argparse.ArgumentParser(description=__doc__);p.add_argument('before',type=Path);p.add_argument('after',type=Path);p.add_argument('prior_glb',type=Path);p.add_argument('candidate_glb',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'base/qa'));from strict_crossing_gate import exact;from topology_gate import GLB
A=json.loads((a.before/'mesh-audit-input.json').read_text());B=json.loads((a.after/'mesh-audit-input.json').read_text());H=json.loads((a.after/'head-geometry.json').read_text());G=json.loads((a.after/'garment-geometry.json').read_text());assert (a.before/'head-geometry.json').read_bytes()==(a.after/'head-geometry.json').read_bytes();assert (a.before/'garment-geometry.json').read_bytes()==(a.after/'garment-geometry.json').read_bytes()
assert A['F']==B['F'] and A['names']==B['names'] and A['P'][0]==B['P'][0];assert len(A['P'])==73 and len(G)==13
anchors=json.loads(subprocess.check_output(['node','--input-type=module','-e',"import {crownFormAnchors} from './reference/manju/crown-form-sculpt.mjs';console.log(JSON.stringify(crownFormAnchors))"],cwd=Path(__file__).resolve().parents[2]));assert len(anchors)==16 and sum(map(len,anchors.values()))==385;assert set(anchors)<=set(A['names'])
names=A['names']+['HEAD']+['CLOTH:'+g['name'] for g in G];groups=[];faces=[];loc=[];off=0;vbefore=[];vafter=[];sel=[];changes=[]
for i,(x,y,f) in enumerate(zip(A['P']+[H['vertices']]+[g['P'] for g in G],B['P']+[H['vertices']]+[g['P'] for g in G],A['F']+[H['faces']]+[g['F'] for g in G])):
 x=np.asarray(x);y=np.asarray(y);f=np.asarray(f,int);m=(x!=y).any(1);s=m[f].any(1);vbefore.append(x);vafter.append(y);faces.append(f+off);groups.extend([i]*len(f));loc.extend(range(len(f)));sel.extend(s);off+=len(x)
 if not m.any():continue
 assert 0<i<73 and np.array_equal(x[:12],y[:12]) and np.array_equal(x[-2],y[-2]);t=y[f];areas=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)/2;assert areas.min()>1e-12
 old_t=x[f];n0=np.cross(old_t[:,1]-old_t[:,0],old_t[:,2]-old_t[:,0]);n1=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);cos=np.sum(n0*n1,axis=1)/(np.linalg.norm(n0,axis=1)*np.linalg.norm(n1,axis=1));assert np.all(np.isfinite(cos)) and cos.min()>0
 lock=anchors.get(names[i],[]);assert np.array_equal(x[lock],y[lock]);
 c=exact(y,f,np.ones(len(f),bool));assert len(c)==0;changes.append(dict(i=i,name=names[i],changed_vertex_rows=int(m.sum()),selected_faces=int(s.sum()),max_delta_H=float(np.linalg.norm(y-x,axis=1).max()),minimum_triangle_area=float(areas.min()),minimum_normal_dot=float(cos.min()),protected_vertices=len(lock),last_ring_fixed=bool(np.array_equal(x[-14:-2],y[-14:-2])),tip_cap_fixed=bool(np.array_equal(x[-1],y[-1]))));print('solid',i,'self0',flush=True)
V=[np.concatenate(vbefore),np.concatenate(vafter)];F=np.concatenate(faces);L=np.array(groups);Q=np.array(loc);sel=np.array(sel);assert sel.any();R=[]
for k,x in enumerate(V):
 r=exact(x,F,sel);R.append({(int(i),int(j))for i,j in r});assert not np.any(L[r]>=73),'Changed crown triangles contact actual head/garment';print('selected contact',k,len(r),flush=True)
assert len(R[1])<len(R[0]);identity=lambda r:sorted([[(names[L[i]],int(Q[i])),(names[L[j]],int(Q[j]))]for i,j in r]);counts=lambda r:dict(Counter(' / '.join(sorted([names[L[i]],names[L[j]]]))for i,j in r))
# Re-read the actual portable asset attributes. Changes are permitted only on
# the known physical pieces and derived hair detail, never head/clothing,
# physical topology/UV, semantic morphs or actual animation time/value streams.
U=GLB(a.prior_glb);W=GLB(a.candidate_glb)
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
u,w=attrs(U),attrs(W);assert u.keys()==w.keys();different=[k for k in u if u[k]!=w[k]];physical=sorted({k[0] for k in different if k[0].startswith('hair_')and not k[0].startswith('hair_detail_')});expected={c['i']for c in changes};assert {int(n.split('_')[1])for n in physical}==expected;assert all(k[0].startswith('hair_')for k in different)
for n in physical:assert u[(n,'indices')]==w[(n,'indices')] and u[(n,'TEXCOORD_0')]==w[(n,'TEXCOORD_0')]
def animations(g):
 return [(q.get('name'),[(g.values(s['input']),g.values(s['output']),s.get('interpolation','LINEAR'))for s in q['samplers']],[(r['sampler'],r['target'])for r in q['channels']])for q in g.doc.get('animations',[])]
assert animations(U)==animations(W)
# Every real indexed physical POSITION/I row of old and new exporter is the
# same file as each respective mesh audit. This prevents stale browser/audit.
for g,D in [(U,A),(W,B)]:
 for i,n in enumerate(D['names']):
  key=next(o['name']for o in g.doc['nodes']if 'mesh'in o and o.get('name','').startswith('hair_'+str(i).zfill(2)+'_'));v=g.sample(key,0);assert np.array_equal(np.array(v['pos'],'f4'),np.array(D['P'][i],'f4'))and np.array_equal(np.array(v['idx']).reshape(-1,3),np.array(D['F'][i])),key
out={'actual_asset_sha256':hashlib.sha256(W.raw).hexdigest(),'actual_asset_bytes':len(W.raw),'physical_changes':changes,'physical_unchanged':73-len(changes),'selected_faces':int(sel.sum()),'assembly_triangles':len(F),'selected_old_count':len(R[0]),'selected_new_count':len(R[1]),'new_pair_count':len(R[1]-R[0]),'removed_pair_count':len(R[0]-R[1]),'old_selected_pairs':identity(R[0]),'new_selected_pairs':identity(R[1]),'selected_new_head':0,'selected_old_head':0,'selected_new_garment':0,'selected_old_garment':0,'old_hair_pair_counts':counts(R[0]),'new_hair_pair_counts':counts(R[1]),'actual_glb_attribute_count':len(u),'actual_changed_attrs':different,'animation_data_equal':True}
a.out.write_text(json.dumps(out,separators=(',',':')));print({k:v for k,v in out.items()if isinstance(v,(int,bool,str))},flush=True)
