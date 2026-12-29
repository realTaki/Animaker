"""Independent actual-native GLB readback and source-relative physical/visual local cap evaluation."""
from source import *
import argparse,time
from scipy.spatial.transform import Rotation
from strict_crossing_gate import exact
from render_views import Camera,raster,clay
from PIL import Image,ImageDraw,ImageFont
def d2(q,T):
 a,b,c=T.transpose(1,0,2);e=b-a;f=c-a;w=q-a;ee=np.einsum('ij,ij->i',e,e);ff=np.einsum('ij,ij->i',f,f);ef=np.einsum('ij,ij->i',e,f);we=np.einsum('ij,ij->i',w,e);wf=np.einsum('ij,ij->i',w,f);den=ee*ff-ef*ef;ok=den>1e-28;u=np.divide(we*ff-wf*ef,den,out=np.zeros_like(den),where=ok);v=np.divide(wf*ee-we*ef,den,out=np.zeros_like(den),where=ok);inside=ok&(u>=0)&(v>=0)&(1-u-v>=0);rr=w-u[:,None]*e-v[:,None]*f;d=np.where(inside,np.einsum('ij,ij->i',rr,rr),np.inf)
 for x,y in ((a,b),(b,c),(c,a)):
  h=y-x;w0=q-x;norm=np.einsum('ij,ij->i',h,h);g=np.divide(np.einsum('ij,ij->i',w0,h),norm,out=np.zeros_like(norm),where=norm>1e-28);w0-=np.clip(g,0,1)[:,None]*h;d=np.minimum(d,np.einsum('ij,ij->i',w0,w0))
 return d
def surface(A,B):
 w=np.array([[i,j,4-i-j]for i in range(5)for j in range(5-i)],float)/4
 qa=np.einsum('bi,tic->tbc',w,A).reshape(-1,3);qb=np.einsum('bi,tic->tbc',w,B).reshape(-1,3);x=np.sqrt([max(0,d2(q,B).min())for q in qa])*1000;y=np.sqrt([max(0,d2(q,A).min())for q in qb])*1000
 return {'source_to_candidate_max_mm':float(x.max()),'candidate_to_source_max_mm':float(y.max()),'bidirectional_max_mm':float(max(x.max(),y.max())),'bidirectional_RMS_mm':float(np.sqrt(np.mean(np.r_[x,y]**2))),'source_samples':len(x),'candidate_samples':len(y)}
def rots(m):
 roots=sorted({int(i)for g in m.doc['extensions']['VRM']['secondaryAnimation']['boneGroups']if g.get('comment')=='Hair'for i in g['bones']});head=next(x['node']for x in m.doc['extensions']['VRM']['humanoid']['humanBones']if x['bone']=='head')
 sig=np.where(np.arange(len(roots))%2==0,1,-1)
 def R(axis,d):return Rotation.from_euler(axis,d,degrees=True).as_matrix()
 return {'rest':None,'HairRoots_Xalt20':{m.nodes[i]['name']:R('x',20*s)for i,s in zip(roots,sig)},'HairRoots_Zopp18':{m.nodes[i]['name']:R('z',-18*s)for i,s in zip(roots,sig)},'Head_Y20':{m.nodes[head]['name']:R('y',20)}}
def scene(parts,rawbind,source_face_offsets,keep=None):
 P=[];F=[];ids=[];poff=0;hair_origin=None;hair_local_F=None;hair_local_P=None;duperr=0.
 for part in parts:
  source_offset=source_face_offsets[part.name]
  if part.name=='Hair/0':
   V,ii,iv=np.unique(rawbind,axis=0,return_index=True,return_inverse=True);Q=part.points[ii];duperr=float(np.max(abs(part.points-Q[iv])));assert duperr<=1e-8
   ff=iv[part.triangles];P.append(Q);F.append(ff+poff);hair_origin=poff;hair_local_F=ff;hair_local_P=Q
   ids.append(np.arange(len(ff))+source_offset if keep is None else keep+source_offset);poff+=len(Q)
  else:
   P.append(part.points);F.append(part.triangles+poff);ids.append(np.arange(len(part.triangles))+source_offset);poff+=len(part.points)
 return np.vstack(P),np.vstack(F),np.r_[tuple(ids)],hair_local_P,hair_local_F,duperr
def pairs(P,F,IDs,select):
 z=exact(P,F,np.isin(IDs,np.asarray(select,int)));return {tuple(sorted(map(int,w)))for w in IDs[z]}
def main(src,qualification,candidate,out):
 start=time.monotonic();Q=Path(qualification);C=Path(candidate);D=Path(out);D.mkdir(parents=True,exist_ok=True);qu=json.loads((Q/'qualification.json').read_text());rec=json.loads((C/'candidate-receipt.json').read_text());assert qu['qualified'] and sha(C/'candidate.vrm')==rec['candidate_sha256'] and sha(Q/'private-source-local-roster.json')==rec['private_source_roster_sha256']==qu['private_original_roster_sha256']
 ro=json.loads((Q/'private-source-local-roster.json').read_text());maps=json.loads((C/'private-face-index-map.json').read_text());keep=np.array(maps['surviving_original_face_rows']);slots=np.array(maps['endpoint_raw_slots']);A,rows,*_=source(src);B=PosedGLB(C/'candidate.vrm');r=next(z for z in rows if z['name']=='Hair/0');acc=r['p']['attributes']['POSITION'];rawA=A.array(acc);rawB=B.array(acc)
 rawFA=A.triangles('Hair/0',r['p']);rawFB=B.triangles('Hair/0',r['p']);assert np.array_equal(rawFA[keep],rawFB)
 pa0=A.parts();pb0=B.parts();assert [x.name for x in pa0]==[x.name for x in pb0];off=0;offset={}
 for p in pa0:offset[p.name]=off;off+=len(p.triangles)
 ho=offset['Hair/0'];source_hair_rest=next(p.points for p in pa0 if p.name=='Hair/0');capids=np.r_[tuple(np.asarray(z['original_cap_faces'])+ho for z in ro)]
 res=[];private_contacts=[];gate_quality=True;gate_surface=True;gate_disp=True;gate_top=True;gate_no_new=True;gate_restpose_attr=True;restcache=None
 for name,turn in rots(A).items():
  s=time.monotonic();pa=A.parts(turn=turn);pb=B.parts(turn=turn);assert [p.name for p in pa]==[p.name for p in pb]
  pp0=next(p.points for p in pa if p.name=='Hair/0');pp1=next(p.points for p in pb if p.name=='Hair/0');other=np.setdiff1d(np.arange(len(pp0)),slots)
  nonlocalerr=float(np.max(abs(pp0[other]-pp1[other])))
  for a0,b0 in zip(pa,pb):
   if a0.name!='Hair/0':nonlocalerr=max(nonlocalerr,float(np.max(abs(a0.points-b0.points))));assert np.array_equal(a0.triangles,b0.triangles)
  gate_restpose_attr&=nonlocalerr<=1e-9
  SA=scene(pa,rawA,offset);SB=scene(pb,rawB,offset,keep)
  AP,AF,AI,Ah,Af,ade=SA;BP,BF,BI,Bh,Bf,bde=SB
  if name=='rest':restcache=(SA,SB)
  setA=pairs(AP,AF,AI,capids);setB=pairs(BP,BF,BI,capids);new=setB-setA;gate_no_new&=not new
  per=[]
  for z in ro:
   cap=np.asarray(z['original_cap_faces']);own=np.asarray(z['original_owner_faces']);ownset=set(own+ho);capset=set(cap+ho);rawslots=np.asarray(z['cap_raw_slots']);cap1=np.flatnonzero(np.isin(keep,cap));own1=np.flatnonzero(np.isin(keep,own))
   ta=top(Ah,Af[own]);tb=top(Bh,Bf[own1]);topok=tb['Euler']==2 and tb['boundary']==tb['nonmanifold']==tb['bad_winding']==tb['duplicates']==tb['degenerate']==0 and np.sign(tb['signed_volume_mm3'])==np.sign(ta['signed_volume_mm3']) and tb['T']==ta['T']-len(z['combinatorial_expected_deleted_faces']);gate_top&=topok
   qa=quality(pp0,rawFA[cap]);qb=quality(pp1,rawFB[cap1]);qok=qb['min']>=.02 and qb['median']>=10*qa['median'];gate_quality&=qok
   dist=surface(pp0[rawFA[cap]],pp1[rawFB[cap1]]);gate_surface&=dist['bidirectional_max_mm']<=.01
   disp=float(np.linalg.norm(pp1[rawslots]-pp0[rawslots],axis=1).max()*1000);du=float(np.max(abs(pp1[rawslots]-pp1[rawslots][0])));gate_disp&=disp<=.01 and du<=1e-8
   nextslots=np.setdiff1d(np.unique(rawFA[cap]),rawslots)
   source_move=float(np.linalg.norm(pp0[rawslots]-source_hair_rest[rawslots],axis=1).max()*1000);source_next_move=float(np.linalg.norm(pp0[nextslots]-source_hair_rest[nextslots],axis=1).max()*1000)
   def count(x):
    pp={a for a in x if set(a)&capset};internal=sum(set(a)<=ownset for a in pp);return {'all':len(pp),'same_owner':internal,'external':len(pp)-internal}
   per.append({'owner':z['owner'],'A_topology':ta,'B_topology':tb,'A_incident_q':qa,'B_fan_q':qb,'quality_gate':bool(qok),'topology_gate':bool(topok),'surface':dist,'actual_endpoint_max_displacement_mm':disp,'actual_candidate_apex_raw_twin_max_m':du,'source_diagnostic_endpoint_movement_mm':source_move,'source_diagnostic_next_ring_movement_mm':source_next_move,'A_strict_contacts':count(setA),'B_strict_contacts':count(setB),'new_contact_count':count(new)})
  private_contacts.append({'pose':name,'source_original_face_pairs':sorted(setA),'candidate_surviving_face_pairs':sorted(setB),'new_pairs':sorted(new)})
  res.append({'pose':name,'native_diagnostic_not_authored_clip':name!='rest','nonendpoint_native_pose_max_abs_m':nonlocalerr,'source_hair_raw_weld_pose_max_m':ade,'candidate_hair_raw_weld_pose_max_m':bde,'A_strict_pairs':len(setA),'B_strict_pairs':len(setB),'new_strict_pairs':len(new),'actual_owner_caps':per,'pose_elapsed_s':time.monotonic()-s})
  print(name,'cross',len(setA),len(setB),'new',len(new),[(r0['owner'],r0['B_fan_q']['min'],r0['actual_endpoint_max_displacement_mm'],r0['surface']['bidirectional_max_mm'])for r0 in per],flush=True)
 # Actual opaque full source geometric visual rest compare 8 identical fixed cameras. No stock material simulation.
 SA,SB=restcache;AP,AF,AI,*_=SA;BP,BF,BI,*_=SB;rawrest=source_hair_rest[np.unique(rawFA)];center=(rawrest.min(0)+rawrest.max(0))/2;span=float(np.ptp(rawrest,axis=0).max()*1.25);vis=[];images=[];gate_vis=True
 for i,yaw in enumerate((0,45,90,135,180,225,270,315)):
  cam=Camera(center,span,yaw,0,size=(512,512));ha,_,_=raster(cam(AP),AF,cam.size,False);hb,_,_=raster(cam(BP),BF,cam.size,False);sa=ha>=0;sb=hb>=0;union=int((sa|sb).sum());diff=int((sa^sb).sum());gate_vis&=(diff/max(union,1)<=.0001)
  va=np.zeros(ha.shape,bool);vb=np.zeros(hb.shape,bool);va[sa]=np.isin(AI[ha[sa]],capids);vb[sb]=np.isin(BI[hb[sb]],capids)
  ia=clay(AP,AF,ha,cam);ib=clay(BP,BF,hb,cam);rgbdiff=int(np.any(ia!=ib,axis=2).sum());vis.append({'yaw_deg':yaw,'full_source_silhouette_union_px':union,'silhouette_xor_px':diff,'silhouette_xor_fraction':diff/max(union,1),'A_visible_incident_pixels':int(va.sum()),'B_visible_incident_pixels':int(vb.sum()),'ordinary_geometry_clay_different_px':rgbdiff})
  if yaw in (0,90,180,270):images.append((yaw,ia,ib))
 board=Image.new('RGB',(4*300,2*(300+23)+50),(245,243,239));d=ImageDraw.Draw(board);font=lambda n:ImageFont.load_default(size=n);d.text((8,7),'Actual native full-context geometry rest: A original / B two tiny root caps',font=font(21),fill='#234057');d.text((8,33),'Opaque clay only; native material/shader art not evaluated',font=font(13),fill='#234057')
 for j,(yaw,ia,ib)in enumerate(images):
  for ri,(title,im)in enumerate((('A original',ia),('B physical apex',ib))):
   x=j*300;y=50+ri*323;board.paste(Image.fromarray(im).resize((300,300)),(x,y+23));d.text((x+6,y+4),f'{title} · yaw {yaw}°',font=font(13),fill='#234057')
 board.save(D/'private-actual-geometry-board.jpg',quality=91)
 dump(D/'private-source-relative-contact-pairs.json',private_contacts)
 gates={'native_export_exact_scope_and_expected_faces':bool(rec['removed_T']==10 and rec['all_nonendpoint_raw_P_exact']and rec['all_original_surviving_raw_indices_exact_order']and rec['binary_diff_only_approved_spans']),'actual_all_pose_closed_topology_winding':bool(gate_top),'actual_all_pose_q_min_and_median':bool(gate_quality),'actual_all_pose_endpoint_displacement_and_exact_apex':bool(gate_disp),'actual_local_surface_samples_le001mm':bool(gate_surface),'actual_native_nonendpoint_pose_exact':bool(gate_restpose_attr),'actual_all_pose_no_new_strict_pair_identity':bool(gate_no_new),'actual_rest_geometric_silhouette_noninferior':bool(gate_vis)}
 out={'source_sha256':SHA,'candidate_sha256':rec['candidate_sha256'],'full_native_source_T':off,'full_native_candidate_T':off-10,'actual_cap_patch_T_removed':10,'source_authored_clips':0,'native_diagnostic_pose_count':3,'actual_pose_results':res,'actual_rest_geometry_views':vis,'primary_gates':gates,'scope_pass':all(gates.values()),'private_strict_pair_receipt_sha256':sha(D/'private-source-relative-contact-pairs.json'),'elapsed_evaluation_seconds':time.monotonic()-start}
 dump(D/'result.json',out);print(gates,'PASS',out['scope_pass'],'views',vis,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('qualification');p.add_argument('candidate');p.add_argument('out');a=p.parse_args();main(a.source,a.qualification,a.candidate,a.out)
