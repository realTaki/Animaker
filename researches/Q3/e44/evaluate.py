"""Independent native frame-source geometry, strict stable source contacts and new held camera evaluation."""
from native import *
import argparse,time
from scipy.ndimage import binary_erosion,distance_transform_edt
from strict_crossing_gate import exact
from render_views import Camera,raster,clay
from PIL import Image,ImageDraw,ImageFont
# Actual prelocked e44 camera roster; native source helper constant from prior scope is unused.
VIEWS=((26,8),(71,-14),(116,18),(161,-12),(206,14),(251,-18),(296,12),(341,-8))
def stat(x):
 x=np.asarray(x,float);return {'RMS_mm':float(np.sqrt(np.mean(x*x))),'mean_mm':float(x.mean()),'p95_mm':float(np.percentile(x,95)),'max_mm':float(x.max())}
def actual_scene(st,mod,turn):
 parts={p.name:p for p in mod.parts(turn=turn)};srcmod=st['m'];records=st['records'];original=np.vstack([srcmod.array(r['p']['attributes']['POSITION'])[r['used']]for r in records]);V,first,iv=np.unique(original,axis=0,return_index=True,return_inverse=True);assert np.array_equal(V,st['V']);Q=np.vstack([parts[r['name']].points[r['used']]for r in records]);VW=Q[first];dup=float(np.max(abs(Q-VW[iv])));sel_names=set(r['name']for r in records)
 pp=[VW];ff=[st['G']];off=len(VW)
 for nm,r in parts.items():
  if nm in sel_names:continue
  pp.append(r.points);ff.append(r.triangles+off);off+=len(r.points)
 P,F=np.vstack(pp),np.vstack(ff);OWN=np.r_[st['fo'],np.zeros(len(F)-len(st['fo']),int)];assert len(F)==st['native_geom_info']['source_full_T'];return P,F,OWN,parts,dup

def strict(P,F,own,target):
 q=exact(P,F,own==target);return {tuple(map(int,z))for z in q}
def area(P,F):return np.linalg.norm(np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]),axis=1)
def volume(P,F):return np.einsum('ij,ij->i',P[F[:,0]],np.cross(P[F[:,1]],P[F[:,2]])).sum()/6.

def nearest_exact(query,T,chunk=128):
 # Exact point-to-triangle (interior planar projection or one of 3 finite edges), vectorized batches.
 a,b,c=T.transpose(1,0,2);e=b-a;f=c-a;ee=(e*e).sum(1);ff=(f*f).sum(1);ef=(e*f).sum(1);den=ee*ff-ef*ef;ok=den>1e-28;out=[]
 edges=[(i,j-i,np.sum((j-i)**2,axis=1))for i,j in [(a,b),(b,c),(c,a)]]
 for st in range(0,len(query),chunk):
  q=query[st:st+chunk];w=q[:,None,:]-a[None,:,:];we=np.einsum('qti,ti->qt',w,e);wf=np.einsum('qti,ti->qt',w,f);u=np.divide(we*ff-wf*ef,den,out=np.zeros_like(we),where=ok);v=np.divide(wf*ee-we*ef,den,out=np.zeros_like(wf),where=ok);inside=ok[None,:]&(u>=0)&(v>=0)&(u+v<=1);p=w-u[:,:,None]*e-v[:,:,None]*f;d=np.where(inside,np.sum(p*p,axis=2),np.inf)
  for x,h,n in edges:
   v0=q[:,None,:]-x[None,:,:];t=np.divide(np.einsum('qti,ti->qt',v0,h),n,out=np.zeros_like(d),where=n>1e-28);v0-=np.clip(t,0,1)[:,:,None]*h;d=np.minimum(d,np.sum(v0*v0,axis=2))
  out.extend(np.sqrt(np.maximum(0.,d.min(1))))
 return np.asarray(out)*1000.

def surface(TA,TB):
 bary=np.array([[i,j,4-i-j]for i in range(5)for j in range(5-i)],float)/4.;a=np.einsum('ki,tij->tkj',bary,TA).reshape(-1,3);b=np.einsum('ki,tij->tkj',bary,TB).reshape(-1,3);d=nearest_exact(a,TB);e=nearest_exact(b,TA);return {'source_to_reconstruction':stat(d),'reconstruction_to_source':stat(e),'bidirectional':stat(np.r_[d,e]),'samples_each':len(a)}

def nonlocal_error(st,base,cand):
 # Source Pee shares position accessor across native primitives. Only actually indexed rows count as geometry;
 # all original non-target raw POSITION bytes were verified separately by the exporter.
 name=st['r']['name'];coords=st['rawcoords'];slots=st['rawids'][(coords[:,0]>=2)&(coords[:,0]<len(st['P4'])-2)];err=0.
 for k,p in base.items():
  b=cand[k];assert np.array_equal(p.triangles,b.triangles);used=np.unique(p.triangles)
  if k==name:used=np.setdiff1d(used,slots)
  if len(used):err=max(err,float(np.max(abs(p.points[used]-b.points[used]))))
 return err

def mask(H,OWN,target):
 z=np.zeros(H.shape,bool);ok=H>=0;z[ok]=OWN[H[ok]]==target;return z

def overlap(a,b):
 inter=int((a&b).sum());union=int((a|b).sum());return {'source_pixels':int(a.sum()),'candidate_pixels':int(b.sum()),'intersection_pixels':inter,'union_pixels':union,'iou':float(inter/union)if union else None}
def contour(a,b):
 ea=a&~binary_erosion(a);eb=b&~binary_erosion(b)
 if not ea.any() or not eb.any():return None
 x=distance_transform_edt(~eb)[ea];y=distance_transform_edt(~ea)[eb];return {'mean_px':float(np.mean(np.r_[x,y])),'p95_px':float(np.percentile(np.r_[x,y],95)),'sample_count':len(x)+len(y)}

def summarize_views(rec):
 s=[r['owner_overlap']for r in rec if r['owner_overlap']['union_pixels']];f=[r['full_overlap']for r in rec];iou=lambda r:sum(z['intersection_pixels']for z in r)/max(1,sum(z['union_pixels']for z in r))
 c=[r['owner_contour']for r in rec if r['owner_contour'] is not None]
 return {'eligible_owner_view_states':len(s),'both_empty_owner_view_states':len(rec)-len(s),'owner_visible_pooled_iou':iou(s),'owner_visible_worst_eligible_iou':min(z['iou']for z in s)if s else 0.,'full_silhouette_pooled_iou':iou(f),'target_source_visible_pixels_total':sum(z['source_pixels']for z in s),'target_candidate_visible_pixels_total':sum(z['candidate_pixels']for z in s),'owner_contour_mean_of_view_means_px':float(np.mean([z['mean_px']for z in c]))if c else None,'owner_contour_mean_of_view_p95_px':float(np.mean([z['p95_px']for z in c]))if c else None}

def angle_stats(a,b):
 x=np.degrees(np.arccos(np.clip(np.sum(a*b,axis=1),-1,1)));return {'RMS_deg':float(np.sqrt(np.mean(x*x))),'mean_deg':float(x.mean()),'median_deg':float(np.median(x)),'p95_deg':float(np.percentile(x,95)),'max_deg':float(x.max()),'count':len(x)}
def frame_jumps(N,T):
 q=[]
 for i in range(1,len(T)):
  a,b=T[i-1],T[i];v=np.cross(a,b);s=np.linalg.norm(v);c=np.clip(a@b,-1,1);x=N[i-1]
  if s>=1e-12:
   u=v/s;x=x*c+np.cross(u,x)*s+u*(u@x)*(1-c)
  else:assert c>0
  x-=b*(x@b);x/=np.linalg.norm(x);q.append(float(np.degrees(np.arccos(np.clip(x@N[i],-1,1)))))
 return {'max_deg':max(q),'p90_deg':float(np.percentile(q,90)),'count_ge30deg':int(sum(v>=30 for v in q))}

def main(a):
 t0=time.monotonic();out=a.out;out.mkdir(parents=True,exist_ok=True);qq=json.loads((a.qualification/'qualification.json').read_text());rec=json.loads((a.candidates/'candidate-receipt.json').read_text());assert qq['qualified'] and rec['qualification_sha256']==sha(a.qualification/'qualification.json') and not rec['original_source_hidden_frame_or_new_view_eval_run'];res={}
 for name,src in [('Pee-AvatarSample-A',a.pee),('Miry-imagine-anime',a.miry)]:
  t1=time.monotonic();d=out/name;d.mkdir(exist_ok=True);s=geometry(name,src);target=s['target'];rr=qq['actual_sources'][name];truth=a.qualification/'private'/f'{name}-private-evaluator-truth.npz';common=a.qualification/'private'/f'{name}-common-frame-input.npz';assert sha(truth)==rr['private_evaluator_truth_sha256'] and sha(common)==rr['common_frame_input_sha256'];z=np.load(truth);c=np.load(common);dom=z['domain_rows'];hidden=dom[1:];assert np.array_equal(s['P4'],z['original_P4']);Ntrue=z['true_material_frame_N'];T=c['known_tangent'];models={'source':s['m']};summary={};contacts={};imgs={};framesrc=frame_jumps(Ntrue,T)
  for arm in ('A','B'):
   cp=a.candidates/name/f'{arm}.vrm';pp=a.predictions/name/f'{arm}.npz';r=rec['actual_native_candidate_pairs'][name][arm];assert sha(cp)==r['candidate_sha256'] and sha(pp)==r['prediction_sha256'];v=np.load(pp);assert np.array_equal(v['domain_rows'],dom);N=v['predicted_N'];assert np.max(abs(N[0]-Ntrue[0]))<=1e-10;models[arm]=PosedGLB(cp);summary[arm]={'actual_held_subsequent_material_frame_error':angle_stats(N[1:],Ntrue[1:]),'actual_relative_tangent_transport_frame_jumps':frame_jumps(N,T),'poses':{},'views':[]};print(name,arm,'actual source angular RMS',summary[arm]['actual_held_subsequent_material_frame_error']['RMS_deg'],flush=True)
  target_R=s['R'];roots,names,poses=native_poses(models['source']);
  for label,turn in poses.items():
   start=time.monotonic();S0=actual_scene(s,models['source'],turn);P0,F0,O0,pa0,du0=S0;choose=O0==target;Ftarget=F0[choose];srcP=P0[target_R];src_area=area(P0,Ftarget);srcvol=volume(P0,Ftarget);assert du0<=1e-8 and (src_area>1e-16).all() and abs(srcvol)>1e-20;source_cross=strict(P0,F0,O0,target);contacts[label]={'source':sorted(source_cross)};scene={'source':S0}
   if label=='rest':rest=srcP.copy();center=(srcP.reshape(-1,3).max(0)+srcP.reshape(-1,3).min(0))/2;span=float(1.4*np.ptp(srcP.reshape(-1,3),axis=0).max())
   movement=stat(np.linalg.norm(srcP-rest,axis=2)*1000.)
   for arm in ('A','B'):
    X=actual_scene(s,models[arm],turn);P,F,OWN,parts,dr=X;scene[arm]=X;assert np.array_equal(F,F0)and np.array_equal(OWN,O0);non=nonlocal_error(s,pa0,parts);p=P[target_R];diff=np.linalg.norm(p-srcP,axis=2)*1000.;held=diff[hidden];ferr=surface(P0[Ftarget],P[Ftarget]);cross=strict(P,F,OWN,target);novel=cross-source_cross;lost=source_cross-cross;contacts[label][arm]={'pairs':sorted(cross),'new':sorted(novel),'lost':sorted(lost)}
    def count(z):
     own=sum(bool(choose[i]and choose[j])for i,j in z);return {'all':len(z),'own':own,'external':len(z)-own}
    ar=area(P,Ftarget);vol=volume(P,Ftarget);deg=int(np.sum((ar<=1e-16)&(src_area>1e-16)));ns=np.cross(P0[Ftarget[:,1]]-P0[Ftarget[:,0]],P0[Ftarget[:,2]]-P0[Ftarget[:,0]]);nt=np.cross(P[Ftarget[:,1]]-P[Ftarget[:,0]],P[Ftarget[:,2]]-P[Ftarget[:,0]]);flip=int(np.sum(np.einsum('ij,ij->i',ns,nt)<=0));cent=np.linalg.norm(p.mean(1)-srcP.mean(1),axis=1)*1000.;rows_fixed=np.r_[:3,len(srcP)-2:len(srcP)];anchor=float(diff[2].max());fixed=float(diff[rows_fixed].max())
    summary[arm]['poses'][label]={'source_actual_diagnostic_not_authored_clip':label!='rest','actual_source_motion':movement,'source_all_native_target_vertex_error':stat(diff),'actual_held_interior_labelled_vertex_error':stat(held),'source_centerline_native_error':stat(cent),'true_unlabelled_sampled_surface_error':ferr,'exact_initial_anchor_max_error_mm':anchor,'four_external_plus_anchor_max_error_mm':fixed,'native_nonlocal_actual_indexed_pose_max_error_m':non,'native_raw_duplicate_pose_error_m':dr,'new_degenerate_faces':deg,'native_signed_volume_sign_same':bool(np.sign(vol)==np.sign(srcvol)),'source_relative_face_normal_nonpositive_dot_count':flip,'source_original_strict_contacts':count(source_cross),'candidate_strict_contacts':count(cross),'novel_source_relative_strict_contacts':count(novel),'removed_source_strict_contacts':count(lost)}
    print(name,arm,label,'held RMS',stat(held)['RMS_mm'],'surface',ferr['bidirectional']['RMS_mm'],'novel',len(novel),flush=True)
   if label in ('rest','H1'):
    for i,(yaw,pitch)in enumerate(VIEWS):
     cam=Camera(center,span,yaw,pitch,size=(768,768));h0,_,_=raster(cam(P0),F0,cam.size,False);M0=mask(h0,O0,target);f0=h0>=0
     for arm in ('A','B'):
      P,F,O,*_=scene[arm];h,_,_=raster(cam(P),F,cam.size,False);M=mask(h,O,target);summary[arm]['views'].append({'pose':label,'yaw_deg':yaw,'pitch_deg':pitch,'owner_overlap':overlap(M0,M),'full_overlap':overlap(f0,h>=0),'owner_contour':contour(M0,M)})
      if label=='rest'and i in (0,2,4,6):imgs[i,arm]=clay(P,F,h,cam)
     if label=='rest'and i in (0,2,4,6):imgs[i,'source']=clay(P0,F0,h0,cam)
    print(name,label,'actual new full context views',len(VIEWS),flush=True)
   print(name,label,'wall',time.monotonic()-start,flush=True)
  board=Image.new('RGB',(4*330,3*353+58),(245,242,237));dr=ImageDraw.Draw(board);font=lambda n:ImageFont.load_default(size=n);dr.text((8,7),f'{name} actual native frame family: source / Frenet / RMF',font=font(24),fill='#234057');dr.text((8,34),'Same known profile and centerline; geometry clay only.',font=font(14),fill='#234057')
  for j,i in enumerate((0,2,4,6)):
   for ri,arm in enumerate(('source','A','B')):
    x=j*330;y=58+ri*353;board.paste(Image.fromarray(imgs[i,arm]).resize((330,330)),(x,y+23));dr.text((x+4,y+4),f'{arm} yaw {VIEWS[i][0]}°, pitch {VIEWS[i][1]}°',font=font(15),fill='#234057')
  board.save(d/'private-native-unseen-board.jpg',quality=90);dump(d/'private-stable-contact-identities.json',contacts)
  for arm,q in summary.items():
   p=q['poses'];vs=summarize_views(q['views']);q['view_aggregate']=vs;q['nonrest_native_pooled_vertex_RMS_mm']=float(np.sqrt(np.mean([p[n]['source_all_native_target_vertex_error']['RMS_mm']**2 for n in ('H1','H2','H3')])));q['novel_source_relative_strict_pair_occurrences']=sum(y['novel_source_relative_strict_contacts']['all']for y in p.values());q['absolute_gates']={'same_native_export_scope_topology_attrs':True,'native_anchor_four_external_and_indexed_nonlocal_duplicate_exact':all(y['four_external_plus_anchor_max_error_mm']<=1e-6 and y['native_nonlocal_actual_indexed_pose_max_error_m']<=1e-9 and y['native_raw_duplicate_pose_error_m']<=1e-8 for y in p.values()),'actual_all_pose_unlabelled_surface_RMS_le2mm':all(y['true_unlabelled_sampled_surface_error']['bidirectional']['RMS_mm']<=2 for y in p.values()),'actual_owner_visible_pooled95_worst90':vs['eligible_owner_view_states']>0 and vs['owner_visible_pooled_iou']>=.95 and vs['owner_visible_worst_eligible_iou']>=.9,'actual_no_novel_source_relative_strict_pairs':q['novel_source_relative_strict_pair_occurrences']==0,'native_no_new_degenerate_and_sign_orientation':all(y['new_degenerate_faces']==0 and y['native_signed_volume_sign_same'] for y in p.values())};q['absolute_pass']=all(q['absolute_gates'].values())
  res[name]={'source_sha256':rr['actual_source_sha256'],'source_native_scope':s['native_geom_info'],'source_actual_material_frame_transport_jumps':framesrc,'candidate_comparison':summary,'private_stable_contact_identities_sha256':sha(d/'private-stable-contact-identities.json'),'actual_evaluation_wall_s':time.monotonic()-t1}
 angA=[];angB=[];geoA=[];geoB=[];compar={}
 for name,z in res.items():
  A,B=z['candidate_comparison']['A'],z['candidate_comparison']['B'];a0=A['actual_held_subsequent_material_frame_error']['RMS_deg'];b0=B['actual_held_subsequent_material_frame_error']['RMS_deg'];a1=A['poses']['rest']['actual_held_interior_labelled_vertex_error']['RMS_mm'];b1=B['poses']['rest']['actual_held_interior_labelled_vertex_error']['RMS_mm'];angA.append(a0);angB.append(b0);geoA.append(a1);geoB.append(b1)
  compar[name]={'held_source_frame_RMS_noninferior_5deg':b0<=a0+5,'held_source_labelled_vertex_RMS_noninferior_0p2mm':b1<=a1+.2,'actual_B_source_surface_RMS_le2_each_pose': B['absolute_gates']['actual_all_pose_unlabelled_surface_RMS_le2mm'],'native_nonrest_pooled_RMS_noninferior_0p2mm':B['nonrest_native_pooled_vertex_RMS_mm']<=A['nonrest_native_pooled_vertex_RMS_mm']+.2,'actual_owner_absolute_and_relative':B['absolute_gates']['actual_owner_visible_pooled95_worst90'] and B['view_aggregate']['owner_visible_pooled_iou']>=A['view_aggregate']['owner_visible_pooled_iou']-.005,'actual_novel_strict_pair_B_zero_and_nonincrease': B['novel_source_relative_strict_pair_occurrences']==0 and B['novel_source_relative_strict_pair_occurrences']<=A['novel_source_relative_strict_pair_occurrences'],'native_topology_original_scope_and_nonlocal_custody':B['absolute_gates']['same_native_export_scope_topology_attrs']and B['absolute_gates']['native_anchor_four_external_and_indexed_nonlocal_duplicate_exact']and B['absolute_gates']['native_no_new_degenerate_and_sign_orientation']}
 am,bm,gm,hm=map(lambda k:float(np.mean(k)),(angA,angB,geoA,geoB));gates={'mean_held_frame_RMS_25pct_and_10deg':bm<=.75*am and am-bm>=10,'mean_held_labelled_vertex_RMS_25pct_and_0p5mm':hm<=.75*gm and gm-hm>=.5,**{k:all(z[k]for z in compar.values())for k in next(iter(compar.values()))}};result={'source_results':res,'known_dense_centerline_and_dephased_profile_oracle':True,'one_shared_signed_initial_rail_only':True,'subsequent_true_source_orientation_evaluator_only':True,'equal_source_A_frame_RMS_deg':am,'equal_source_B_frame_RMS_deg':bm,'equal_source_A_held_labelled_vertex_RMS_mm':gm,'equal_source_B_held_labelled_vertex_RMS_mm':hm,'comparative_gates_by_source':compar,'comparative_gates':gates,'comparison_pass':all(gates.values()),'actual_evaluator_total_seconds':time.monotonic()-t0};dump(out/'result.json',result);print('FINAL',am,bm,gm,hm,gates,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('pee');p.add_argument('miry');p.add_argument('qualification',type=Path);p.add_argument('predictions',type=Path);p.add_argument('candidates',type=Path);p.add_argument('out',type=Path);main(p.parse_args())
