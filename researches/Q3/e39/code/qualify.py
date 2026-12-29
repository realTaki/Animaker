"""Pre-candidate source-only original Kimi cap qualification. No edited mesh or pose scored."""
import argparse,time
from source import *
p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('out',type=Path);a=p.parse_args();D=a.out;D.mkdir(parents=True,exist_ok=True);t=time.monotonic()
m,rows,P,Q,U,F,V,Vw,G,iv,lab,duperr=source(a.source)
rd=next(r for r in rows if r['name']=='Hair/0');pn=rd['p'];at=pn['attributes'];assert int(pn['material'])==17;node=m.nodes[rd['node']];skin=m.doc['skins'][node['skin']];J=m.array(at['JOINTS_0']).astype(int);W=m.array(at['WEIGHTS_0']);N=m.array(at['NORMAL']);UV=m.array(at['TEXCOORD_0']);Pall=m.array(at['POSITION']);Fall=m.triangles(rd['name'],pn)
assert J.shape==W.shape and np.all(J>=0)and np.max(J)<len(skin['joints'])and np.all(np.isfinite(W))and np.min(W)>=0 and np.min(W.sum(1))>0
Jglobal=np.asarray(skin['joints'])[J];dense=np.zeros((len(J),len(m.nodes)));np.add.at(dense,(np.arange(len(J))[:,None],Jglobal),W/W.sum(1,keepdims=True))
posacc=at['POSITION'];idxacc=pn['indices'];doc=m.doc
allprim=[p for mesh in doc['meshes']for p in mesh['primitives']]
pa=doc['accessors'][posacc];pb=doc['bufferViews'][pa['bufferView']];ia=doc['accessors'][idxacc];ib=doc['bufferViews'][ia['bufferView']]
exclusive=sum(p.get('attributes',{}).get('POSITION')==posacc for p in allprim)==1 and sum(p.get('indices')==idxacc for p in allprim)==1
pack=pa['componentType']==5126 and pa['type']=='VEC3'and pa.get('byteOffset',0)==0 and pb.get('byteStride',12)==12 and ia['componentType']==5125 and ia['type']=='SCALAR'and ia.get('byteOffset',0)==0 and ib.get('byteStride',4)==4 and pb['byteLength']==pa['count']*12 and ib['byteLength']==ia['count']*4
skin_names=[m.nodes[i]['name']for i in skin['joints']];assert len(set(skin['joints']))==len(skin['joints'])
ibm=m.array(skin['inverseBindMatrices']);native_world=m.world();move=np.array([native_world[j]for j in skin['joints']])@ibm.reshape(-1,4,4).transpose(0,2,1)
assert np.isfinite(move).all()
roots=sorted({int(i)for g in m.doc['extensions']['VRM']['secondaryAnimation']['boneGroups']if g.get('comment')=='Hair'for i in g['bones']});names=[m.nodes[i]['name']for i in roots]
head=next(x['node']for x in m.doc['extensions']['VRM']['humanoid']['humanBones']if x['bone']=='head')
assert len(roots)==10 and len(set(names))==10 and all(sum(n.get('name')==v for n in m.nodes)==1 for v in names)
native_pose={'source_authored_clips':len(m.doc.get('animations',[])),'native_declared_Hair_root_count':len(roots),'unique_Hair_root_controls':True,'head_control_exists':bool(m.nodes[head].get('name')),'chosen_pose_count_including_rest':4}
raw_local_map=np.full(len(Pall),-1,int);raw_local_map[rd['u']]=iv[rd['off']:rd['off']+rd['count']]
Fphys=raw_local_map[Fall];assert np.min(Fphys)>=0
records=[];private=[]
for k in TARGETS:
 owner=lab==k;R=chart(Vw,U,iv,owner);K=R.shape[1];ids=R[0];nextids=R[1];f=G[owner[G[:,0]]];T=top(Vw,f)
 E=set(map(tuple,np.unique(np.sort(np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1),axis=0)))
 ring_complete=sum(all(tuple(sorted((r[i],r[(i+1)%K])))in E for i in range(K))for r in R)==len(R)
 longitudinal=sum(tuple(sorted((a,b)))in E for i in range(K)for a,b in zip(R[:-1,i],R[1:,i]))==K*(len(R)-1)
 # actual cap incidence in Hair/0 exact original face identities.
 ownerface=np.flatnonzero(owner[Fphys[:,0]]);assert len(ownerface)==len(f)
 capface=np.flatnonzero(np.isin(Fphys,ids).any(1));f0=Fphys[capface];allinside=bool(np.isin(f0,np.r_[ids,nextids]).all());rawslots=np.flatnonzero(np.isin(raw_local_map,ids))
 allsource_idx=np.flatnonzero(np.isin(iv,ids));assert np.all((allsource_idx>=rd['off'])&(allsource_idx<rd['off']+rd['count']))
 # source physical link test only: is contract legal in original graph? no mesh/position construction.
 hyp=f0.copy();hyp[np.isin(hyp,ids)]=-1;dead=np.any(hyp==np.roll(hyp,1,axis=1),axis=1);live=hyp[~dead]
 edges=[];oriented=[]
 for x in live:
  assert np.sum(x==-1)==1
  y=np.roll(x,-int(np.where(x==-1)[0][0]));oriented.append((int(y[1]),int(y[2])));edges.append(tuple(sorted(y[1:])))
 expect={tuple(sorted((x,y)))for x,y in zip(nextids,np.roll(nextids,-1))}
 link=len(live)==K and set(edges)==expect and len(set(edges))==K and len(set(map(tuple,np.sort(live,axis=1))))==K
 cap_width=float(np.max(np.linalg.norm(Vw[ids,None]-Vw[ids][None],axis=-1))*1000);q=quality(Vw,f0)
 original_W=dense[rawslots];weightdiff=float(np.max(np.sum(abs(original_W-original_W[0]),axis=1)));raw_valid=all(np.isfinite(x[rawslots]).all()for x in (Pall,N,UV,W)) and np.all(np.linalg.norm(N[rawslots],axis=1)>.5)
 rawgroups=[int(np.sum(raw_local_map==i))for i in ids];normal_variants=[len(np.unique(N[raw_local_map==i],axis=0))for i in ids];uv_variants=[len(np.unique(UV[raw_local_map==i],axis=0))for i in ids]
 rec={'owner':k,'native_owner_topology':T,'native_ring_count':len(R),'native_rails':K,'native_end_width_mm':cap_width,'source_next_ring_gap_mm':float(np.linalg.norm(Vw[ids].mean(0)-Vw[nextids].mean(0))*1000),'source_incident_T':len(capface),'source_incident_quality':q,'raw_endpoint_slot_count':len(rawslots),'raw_per_physical_endpoint_slots':rawgroups,'native_raw_UV_variant_per_site':uv_variants,'native_raw_normal_variant_per_site':normal_variants,'native_dense_normalized_weight_L1_max':weightdiff,'native_position_morph_targets':len(pn.get('targets',[])),'predicted_combinatorial_removed_T_only':int(dead.sum()),'hypothetical_fan_link_edges':len(edges),'source_no_duplicate_survivor_sites':bool(link)}
 g={'exact_chart_rings_and_longitudinal':ring_complete and longitudinal,'original_owner_closed_oriented_euler2':T['Euler']==2 and T['boundary']==T['nonmanifold']==T['bad_winding']==T['duplicates']==0 and T['signed_volume_mm3']!=0,'original_cap_only_endpoint_next_ring':allinside,'exact_physical_fan_link_and_legal_removals':link and int(dead.sum())==2*K-2,'tiny_finite_poor_incident':0<cap_width<=.05 and q['median']<.01,'exact_raw_endpoint_common_skin':weightdiff<=1e-8 and raw_valid and duperr<=1e-8,'native_source_no_active_target_position_morph':not pn.get('targets'),'source_expected_ring_and_T':(len(R),K,T['T'])==({33:(42,4,332),65:(40,3,236)}[k])}
 rec['gates']={x:bool(y)for x,y in g.items()};rec['qualified']=all(g.values());records.append(rec)
 private.append({'owner':k,'cap_raw_slots':rawslots.tolist(),'endpoint_physical_ids':ids.tolist(),'next_physical_ids':nextids.tolist(),'original_owner_faces':ownerface.tolist(),'original_cap_faces':capface.tolist(),'combinatorial_expected_deleted_faces':capface[dead].tolist(),'target_primitive':rd['name']})
global_g={'original_exclusive_POSITION_and_indices':exclusive,'original_packed_FLOAT32_and_UINT32':pack,'two_distinct_native_source_caps':len(records)==2,'all_source_records_qualified':all(x['qualified']for x in records),'same_original_skin_valid_and_diagnostic_roots':ibm.shape==(len(skin['joints']),16) and len(roots)==10 and len(m.doc.get('animations',[]))==0}
dump(D/'private-source-local-roster.json',private)
rec={'source_sha256':SHA,'source_full_native_selected_hair_T':len(F),'native_physical_hair_owners':int(len(np.unique(lab))),'native_source_exact_rest_duplicate_max_m':duperr,'source_selected_native_Hair0_T':len(Fall),'source_selected_native_Hair0_raw_V':len(Pall),'native_pose_contract':native_pose,'source_skin_joint_count':len(skin['joints']),'source_raw_accessors_exclusive':exclusive,'source_gates':{k:bool(v)for k,v in global_g.items()},'owner_records':records,'qualified':all(global_g.values()),'private_original_roster_sha256':sha(D/'private-source-local-roster.json'),'actual_candidate_geometry_created':False,'qualification_seconds':time.monotonic()-t}
dump(D/'qualification.json',rec);print(rec,flush=True)
