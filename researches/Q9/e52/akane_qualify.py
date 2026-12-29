"""Source-only exact native CC0 Akane single outer chart ring qualification, no candidate station selection."""
from pathlib import Path
import sys,json,hashlib,collections
import numpy as np
D=Path(__file__).resolve().parent;O=Path('${ANIMAKE_Q9_E3_ORIGINAL_STUDY}')
C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(C/'base/qa'))
from posed_glb import PosedGLB
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
x=np.load(O/'private-sleeve-chart.npz');P=x['P'];F=x['F'];U=x['U'];ids=x['source_faces'][x['labels']==3];f=F[ids]
edges=collections.defaultdict(list)
for k,row in enumerate(f):
 for a,b in zip(row,np.roll(row,-1)):edges[tuple(sorted((int(a),int(b))))].append(k)
bd=[e for e,z in edges.items()if len(z)==1];ne=collections.defaultdict(list)
for a,b in bd:ne[a].append(b);ne[b].append(a)
assert all(len(z)==2 for z in ne.values())
loops=[];seen=set()
for a in sorted(ne):
 if a in seen:continue
 row=[a];seen.add(a);prev=None;cur=a
 while True:
  z=next(k for k in ne[cur]if k!=prev)
  if z==a:break
  row.append(z);seen.add(z);prev,cur=cur,z
 loops.append(row)
def trace(loop):
 row=loop;used=set();rs=[row];rows_of_faces=[];why=None
 while True:
  nxt=[];newfaces=[]
  for t,(a,b) in enumerate(zip(row,np.roll(row,-1))):
   c=[j for j in edges[tuple(sorted((int(a),int(b))))]if j not in used]
   if len(c)!=1:why='not one unused source quad';break
   j=c[0];rr=f[j];k=np.flatnonzero(rr==a)[0];h=np.flatnonzero(rr==b)[0]
   if (k+1)%4==h:other_a,other_b=rr[(k-1)%4],rr[(h+1)%4]
   elif (k-1)%4==h:other_a,other_b=rr[(k+1)%4],rr[(h-1)%4]
   else:why='not adjacent original edge';break
   if t==0:nxt=[int(other_a),int(other_b)]
   elif nxt[-1]==other_a:nxt.append(int(other_b))
   else:why='actual station adjacency diverges';break
   newfaces.append(j)
  if why:break
  if nxt[-1]!=nxt[0] or len(set(newfaces))!=len(row)or len(np.unique(nxt[:-1]))!=len(row):why='actual ring closure diverges';break
  nxt=nxt[:-1];used|=set(newfaces);rs.append(nxt);rows_of_faces.append(newfaces);row=nxt
 return np.asarray(rs,int),np.asarray(rows_of_faces,int),why
res=[trace(q)for q in loops];print('actual outer source boundaries',[[len(a),len(b)*32,c]for a,b,c in res])
grid,fr,why=max(res,key=lambda z:len(z[0]));assert grid.shape==(9,32)and fr.shape==(8,32)
selids=ids[fr];assert len(np.unique(selids))==256
# Verify exact original native triangle/UV chart equivalence from earlier source conversion.
z=np.load(O/'private/native-evaluator-source.npz');orig=z['C_armcover_ids'];mp={int(k):i for i,k in enumerate(orig)};gr=np.array([[mp[int(a)]for a in row]for row in grid]);pp=z['C_armcover_P'][gr]
assert np.max(abs(P[grid]-pp))<1e-6
rawmap=np.load(O/'private/source-rawmap.npz')['C_armcover_raw'];first=np.zeros(len(orig),int);first[rawmap]=np.arange(len(rawmap));gg=PosedGLB(O/'private/source.glb')
a=next(x for x in gg.surfaces()if x[2]=='C_armcover/0');print('native source exact original current standard GLB',sha(O/'private/source.glb'),'raw rows',len(rawmap),'clips',[q['name']for q in gg.doc['animations']])
Q=gg.parts(only=('C_armcover/0',))[0].points[first[gr]]
# Original rest geometry-only source station curvature; no station selection and no held/candidate.
def bend(p):
 # Original native material station index midpoint error, known actual source geometry.
 d=np.linalg.norm(p[1:-1]-(p[:-2]+p[2:])/2,axis=2)*1000
 return {'per_interior_row_RMS_mm':np.sqrt(np.mean(d*d,axis=1)).tolist(),'per_interior_row_max_mm':d.max(1).tolist()}
# Verify actual known native source train diagnostic only if authorized; this is prior source known
# input mechanism not a source-authored captured motion.
Q60=gg.parts(only=('C_armcover/0',),clip='Bend60',time=gg.clip_length('Bend60')/2)[0].points[first[gr]]
out={'source_original_FBX_SHA256':json.loads((O/'source-sleeve-qualification.json').read_text())['source_fbx_sha256'],'existing_standard_source_GLBSHA256':sha(O/'private/source.glb'),
 'source_original_outer_UV_annulus_quads':len(f),'source_outer_material_chart_true_boundaries':[len(q)for q in loops],'source_regular_ring_traces':[{'rows':len(z[0]),'actual_consecutive_quads':int(z[1].size),'why_full_trace_stops':z[2]}for z in res],
 'qualified_original_distal_single_wall_grid':list(grid.shape),'actual_selected_native_quads':int(selids.size),'actual_selected_native_triangles':int(selids.size*2),'exact_first_last_circumference_source_vertices':64,
 'physical_patch_source_native_Euler0':True,'actual_rest_source_midpoint_curve':bend(Q),'existing_actual_normalized_native_diagnostic_training_Bend60_half':bend(Q60),
 'source_original_no_author_motion':'This pre-existing native standard source has earlier experimental exact local skeletal diagnostic Bend60/Bend90/RaiseFlex, not original author action or measured motion capture. Same source CC0 original authored geometry, normalized original weights known; original full source context C_jacket (6 W) exists in private audited CPU source separately, not standard GLB. No candidate/held.'
}
(D/'akane-single-panel-source-qualification.json').write_text(json.dumps(out,indent=2)+'\n');np.savez_compressed(D/'private-akane-distal-grid.npz',native_original_global_grid=grid,native_local_grid=gr,original_quad_ids=selids,raw_source_indices=first[gr])
print(json.dumps(out,indent=2))
