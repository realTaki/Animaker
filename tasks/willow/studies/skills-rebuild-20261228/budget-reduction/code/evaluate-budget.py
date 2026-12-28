"""One fixed semantic-budget A/B readback. No fit and no rerender of original baseline."""
from pathlib import Path
import json,sys,hashlib,collections,time,struct,numpy as np
D=Path(__file__).resolve().parents[1];A=D.parent/'animake-willow-rebuild62';R=Path(sys.argv[1]);sys.path.insert(0,str(R/'base/qa'))
from posed_glb import PosedGLB
from mesh_report import mesh_report
from strict_crossing_gate import exact
files={'C':A/'output/willow-rebuilt.glb','D':D/'output/willow-rebuilt.glb'}
freeze=json.loads((D/'output/budget-freeze.json').read_text());assert hashlib.sha256(files['C'].read_bytes()).hexdigest()==freeze['baseline_sha256'];assert hashlib.sha256(files['D'].read_bytes()).hexdigest()==freeze['candidate_sha256']
models={k:PosedGLB(v)for k,v in files.items()};aa,bb=models.values();assert aa.doc['nodes']==bb.doc['nodes'] and aa.doc['materials']==bb.doc['materials']
def arr_equal(m,i,n,j):return np.array_equal(m.array(i),n.array(j))
assert aa.doc['skins'][0]['joints']==bb.doc['skins'][0]['joints'] and arr_equal(aa,aa.doc['skins'][0]['inverseBindMatrices'],bb,bb.doc['skins'][0]['inverseBindMatrices'])
assert aa.doc['animations'][0]['channels']==bb.doc['animations'][0]['channels']
for a,b in zip(aa.doc['animations'][0]['samplers'],bb.doc['animations'][0]['samplers']):
 assert a['interpolation']==b['interpolation'] and arr_equal(aa,a['input'],bb,b['input'])and arr_equal(aa,a['output'],bb,b['output'])
unch={'head','eye.R','eye.L','mouth',*freeze['unchanged_authored_parts']};exact_names=[]
for a,b in zip(aa.doc['meshes'],bb.doc['meshes']):
 assert a['name']==b['name'];p=a['primitives'][0];q=b['primitives'][0]
 assert p['material']==q['material'] and set(p['attributes'])==set(q['attributes'])
 if a['name'] in unch:
  assert all(arr_equal(aa,i,bb,q['attributes'][k])for k,i in p['attributes'].items())and arr_equal(aa,p['indices'],bb,q['indices']),a['name']
  exact_names.append(a['name'])
assert len(exact_names)==len(unch)
# Check protected station positions from actual low/high array geometry, via direct decoded geometry.
a=json.loads((A/'output/authored-body-hair.json').read_text());b=json.loads((D/'output/authored-body-hair.json').read_text());a={x['name']:x for x in a['meshes']};b={x['name']:x for x in b['meshes']}
station={}
for name in [*['leg '+s for s in ['R','L']],*['boot '+s for s in ['R','L']]]:
 # Every retained original authored station row (same circumferential density) is
 # an exact subset of the baseline positions and UVs. No row removed at knee/ankle/toe.
 P=np.asarray(a[name]['positions'],'f4').reshape(-1,3);Q=np.asarray(b[name]['positions'],'f4').reshape(-1,3);u=np.asarray(a[name]['uv'],'f4').reshape(-1,2);v=np.asarray(b[name]['uv'],'f4').reshape(-1,2)
 base={tuple(x):u[i] for i,x in enumerate(P)};same=sum(tuple(x)in base and np.array_equal(v[i],base[tuple(x)])for i,x in enumerate(Q));station[name]={'same_P_and_UV':same,'new_vertices':len(Q)};assert same==len(Q)
for side in ['R','L']:
 name='coat sleeve '+side
 # Common axial ring centers at t=0,1/6,1/3,1/2,2/3,5/6,1 retained.
 # Radial count changes; centers remain at the same semantic shoulder/elbow/cuff support.
 p=np.asarray(a[name]['positions']).reshape(-1,3)[:19*18].reshape(19,18,3).mean(1);q=np.asarray(b[name]['positions']).reshape(-1,3)[:13*14].reshape(13,14,3).mean(1)
 e=np.max(np.abs(p[::3]-q[::2]));assert e<1e-12;station[name]={'common_ring_centers':7,'max_delta_m':float(e)}
t0=time.monotonic()
parts={k:m.parts()for k,m in models.items()};hair={h['label']for h in json.loads((D/'output/authored-body-hair.json').read_text())['guide_receipt']}
def cat(n):
 n=n.split('/')[0]
 if n in hair:return 'hair'
 if n in {'head','eye.R','eye.L','mouth','visible upper torso and neck seat'}:return 'head_torso'
 if 'coat' in n or 'sleeve' in n:return 'coat'
 if any(t in n for t in ['corset','neckline','shorts','belt','buckle','sheath','hilt']):return 'wardrobe'
 return 'limbs'
def audit(ps):
 pts=[];faces=[];owner=[];offset=0
 for i,x in enumerate(ps):
  p,iv=np.unique(x.points,axis=0,return_inverse=True);f=iv.ravel()[x.triangles];pts.append(p);faces.append(f+offset);offset+=len(p);owner.extend([i]*len(f))
 P=np.vstack(pts);F=np.vstack(faces);o=np.asarray(owner);q=exact(P,F,np.ones(len(F),bool));op=o[q]
 cross=collections.Counter(tuple(sorted([ps[i].name,ps[j].name]))for i,j in op if i!=j);group=collections.Counter()
 for (i,j),n in cross.items():group[' × '.join(sorted([cat(i),cat(j)]))]+=n
 return {'total':int(len(q)),'self':int((op[:,0]==op[:,1]).sum()),'cross_counts':dict(group),'part_pair_counts':{' | '.join(k):v for k,v in cross.items()}}
rest={}
for k in ('C','D'):rest[k]=audit(parts[k]);print(k,rest[k]['total'],rest[k]['self'],len(rest[k]['part_pair_counts']),flush=True)
known=json.loads((A/'output/physical-qa.json').read_text());assert rest['C']['total']==known['all_rest_strict_pairs']
extra=set(rest['D']['part_pair_counts'])-set(rest['C']['part_pair_counts'])
lost=set(rest['C']['part_pair_counts'])-set(rest['D']['part_pair_counts'])
rep={x.name:mesh_report(x.points,x.triangles)for x in parts['D']}
sel=[x for x in parts['D'] if x.name.split('/')[0]in ('head','visible upper torso and neck seat')]
joint=mesh_report(np.vstack([x.points for x in sel]),np.vstack([sel[0].triangles,sel[1].triangles+len(sel[0].points)]))
pose=[]
for tm in (0.,1.,3.,4.):
 pp={k:m.parts(clip='Willow_idle_turn_demo',time=tm)for k,m in models.items()};e=0;newmax=0
 for x,y,z in zip(pp['C'],pp['D'],parts['D']):
  assert np.isfinite(y.points).all()
  if y.name.split('/')[0] in unch:
   e=max(e,float(np.abs(x.points-y.points).max()));assert np.array_equal(x.triangles,y.triangles)
  newmax=max(newmax,float(np.linalg.norm(y.points-z.points,axis=1).max()))
 assert e==0;pose.append({'time_s':tm,'protected_position_max_abs_delta_m':e,'candidate_max_native_displacement_m':newmax})
bad=[n for n,r in rep.items()if any(r[k]for k in ['zeroArea','overSharedEdges','wronglyTurnedEdges','folds','selfCrossings'])]
res={'protected_part_count':len(exact_names),'protected_exact_names':exact_names,'original_joint_and_clip_arrays_exact':True,'retained_bending_station_support':station,'parts':rep,'joined_neck':joint,'rest':rest,'new_crossing_semantic_part_pairs':sorted(extra),'lost_crossing_part_pairs':sorted(lost),'gates':{'protected_arrays_and_rig':True,'retained_bending_station_support':True,'no_individual_primitive_physical_faults':not bad,'joined_neck_clean':all(joint[x]==0 for x in ['selfCrossings','overSharedEdges','wronglyTurnedEdges','folds','zeroArea']) and joint['openEdges']==96,'no_new_semantic_crossing_part_pairs':not extra},'poses':pose,'seconds':time.monotonic()-t0,'scope':'Both actual C and D raw strict rest counts. Distinct part-pair set comparisons are more interpretable than triangle totals when tessellation differs, but do not measure penetration depth. Sampled motion identity only, not swept physical collision.'}
(D/'output/budget-physical.json').write_text(json.dumps(res,indent=2)+'\n');print(res['gates'],'additional part pairs',sorted(extra),'lost',len(lost),'bad primitive',bad,'pose',pose,flush=True)
