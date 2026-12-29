from pathlib import Path
import json,sys,hashlib,time,collections
import numpy as np
D=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(D/'frozen-kit/base/qa'))
from posed_glb import PosedGLB
from strict_crossing_gate import cross_exact
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();st=time.monotonic();p9=D/'crescent/willow-v9.glb';p10=D/'ear-group/willow-v10.glb';old=PosedGLB(p9);new=PosedGLB(p10);plan=json.load(open(D/'ear-group/plan.json'));sel={r['native']:r['fixed_through_ring']for r in plan['owners'].values()};A={n:p for _,_,n,p in old.surfaces()};B={n:p for _,_,n,p in new.surfaces()};assert A.keys()==B.keys()and len(A)==82;assert bytes(new.file.bin).startswith(bytes(old.file.bin));assert all(old.doc.get(k)==new.doc.get(k)for k in ['nodes','skins','materials','animations','scenes','textures','images','samplers'])
T=0;out={};fixed={}
for n,p in A.items():
 q=B[n];F=old.triangles(n,p);assert np.array_equal(F,new.triangles(n,q));T+=len(F);assert p.get('material')==q.get('material')
 for k,v in p['attributes'].items():
  if n in sel and k in ('POSITION','NORMAL'):continue
  assert np.array_equal(old.array(v),new.array(q['attributes'][k])),(n,k)
 if n in sel:
  P0=old.array(p['attributes']['POSITION']);P=new.array(q['attributes']['POSITION']);N0=old.array(p['attributes']['NORMAL']);N=new.array(q['attributes']['NORMAL']);mask=np.r_[np.repeat(np.arange((len(P)-2)//8)<=sel[n],8),True,False];fixed[n]=mask;assert np.array_equal(P0[mask],P[mask])and np.array_equal(N0[mask],N[mask]);edge=collections.Counter(tuple(sorted((int(a),int(b))))for f in F for a,b in zip(f,np.roll(f,-1)));direct=collections.Counter((int(a),int(b))for f in F for a,b in zip(f,np.roll(f,-1)));assert all(x==2 for x in edge.values())and all(direct[a,b]==direct[b,a]==1 for a,b in edge);d=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]);assert np.linalg.norm(d,axis=1).min()>1e-12;v=float(np.einsum('ij,ij->i',P[F[:,0]],np.cross(P[F[:,1]],P[F[:,2]])).sum()/6);assert v>0 and len(P)-len(edge)+len(F)==2
  out[n]={'nativeV':len(P),'nativeT':len(F),'changedP':int(np.any(P0!=P,axis=1).sum()),'exactRootAndCapV':int(mask.sum()),'euler2_closed_positive_volume':True,'volume_m3':v,'min_triangle_area_twice_m2':float(np.linalg.norm(d,axis=1).min())}
assert T==59960
pose=[]
for clip,t,receipt0,receipt1 in [(None,0,'crescent/v9-rest-contacts.json','ear-group/v10-rest-contacts.json'),('Willow_idle_turn_demo',1.,'crescent/v9-pose1-contacts.json','ear-group/v10-pose1-contacts.json'),('Willow_idle_turn_demo',3.,'crescent/v9-pose3-contacts.json','ear-group/v10-pose3-contacts.json'),('Shared hand flex diagnostic',.6,None,None)]:
 x={p.name:p for p in old.parts(clip=clip,time=t)};y={p.name:p for p in new.parts(clip=clip,time=t)};assert x.keys()==y.keys()
 for n in x:
  assert np.array_equal(x[n].triangles,y[n].triangles)
  if n not in sel:assert np.array_equal(x[n].points,y[n].points)
  else:assert np.array_equal(x[n].points[fixed[n]],y[n].points[fixed[n]])
 q={'pose':clip or 'rest','time':t,'unchangedOther80':True,'both_actual_root_rows_exact':True}
 if receipt0:
  a,b=[json.load(open(D/f))for f in (receipt0,receipt1)];assert all(r[k]==0 for r in (a,b)for k in ['strict_self_pairs','strict_hair_head_pairs','strict_hair_eyes_mouth_pairs','strict_hair_other_host_pairs']);ids=[]
  for N,R in [(x,a),(y,b)]:
   g=set()
   for r in R['hair_hair_rows']:
    p0,p1=N[r['a']],N[r['b']];a0=p0.points[p0.triangles];b0=p1.points[p1.triangles];lo,hi=a0.min(1),a0.max(1);lo1,hi1=b0.min(1),b0.max(1);mask=((hi>=lo1.min(0))&(lo<=hi1.max(0))).all(1);mask1=((hi1>=lo.min(0))&(lo1<=hi.max(0))).all(1);f=cross_exact(p0.points,p0.triangles,p1.points,p1.triangles,selected_a=mask,selected_b=mask1);assert len(f)==r['count']and f[:8].tolist()==r['firstPairs'];g.update((r['a'],r['b'],int(v[0]),int(v[1]))for v in f)
   ids.append(g)
  q.update({'strict_pair_v9':len(ids[0]),'strict_pair_v10':len(ids[1]),'same_pair_ids':len(ids[0]&ids[1]),'removed_pair_ids':len(ids[0]-ids[1]),'added_pair_ids':len(ids[1]-ids[0]),'zero_self_host_eye_body':True});assert len(ids[0])==3388 and len(ids[1])==3388
 pose.append(q);print(q,flush=True)
r={'prior_sha256':sha(p9),'candidate_sha256':sha(p10),'active_native_parts':len(A),'active_nativeT':T,'same_raw_source_buffer_prefix':True,'all_topology_material_UV_JW_anim_exact':True,'unchanged_other_80':True,'selected_owners':out,'actual_pose_proofs':pose,'elapsed_s':time.monotonic()-st};(D/'ear-group/v10-native-proof.json').write_text(json.dumps(r,indent=2))
