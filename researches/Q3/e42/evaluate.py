"""Independent native GLB source-relative geometry, actual pose, strict stable-face and unseen full-context view evaluation."""
from source import *
import argparse,time
from scipy.ndimage import binary_erosion,distance_transform_edt
from strict_crossing_gate import exact
from render_views import Camera,raster,clay
from PIL import Image,ImageDraw,ImageFont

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
 name=st['r']['name'];slots=st['rawids'];err=0.
 for k,p in base.items():
  b=cand[k];assert np.array_equal(p.triangles,b.triangles)
  if k==name:
   s=np.ones(len(p.points),bool);s[slots]=False;d=p.points[s]-b.points[s]
  else:d=p.points-b.points
  err=max(err,float(np.max(abs(d))))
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

def main(a):
 st0=time.monotonic();out=a.out;out.mkdir(parents=True,exist_ok=True);rec=json.loads((a.candidates/'candidate-receipt.json').read_text());qq=json.loads((a.qualification/'qualification.json').read_text());assert rec['qualification_hash']==sha(a.qualification/'qualification.json')and qq['qualified']and not rec['held_view_or_contact_eval_run'];res={}
 for name,src in [('Miku39s',a.miku),('Kimi',a.kimi)]:
  t0=time.monotonic();s=geometry(name,src);d=out/name;d.mkdir(exist_ok=True);models={'source':s['m']};controls={};target=s['target'];pose_data={};contacts={};visual={'A':[],'B':[]};images={};camera_positions=None;targeted=s['R'];source_info=s['native_geom_info']
  for arm in ('A','B'):
   rr=rec['candidate_pairs'][name][arm];path=a.candidates/name/f'{arm}.vrm';ctl=a.candidates/name/f'{arm}-controls.npz';assert sha(path)==rr['candidate_sha256'] and sha(ctl)==rr['private_controls_sha256'];models[arm]=PosedGLB(path);z=np.load(ctl);assert len(z['ids'])==12;controls[arm]=z['ids'];assert np.array_equal(z['controls'],s['P4'][z['ids']]) and np.array_equal(z['dense'][z['ids']],z['controls']);assert np.array_equal(models[arm].array(s['r']['p']['attributes']['POSITION'])[s['rawids']],z['dense'][s['rawcoords'][:,0],s['rawcoords'][:,1]])
  roots,names,poses=native_poses(models['source']);summary={'A':{'poses':{},'views':[]},'B':{'poses':{},'views':[]}}
  for label,turn in poses.items():
   t1=time.monotonic();base=actual_scene(s,models['source'],turn);PP,FF,OWN,parts,du=base;assert du<=1e-8;choose=OWN==target;Ftarget=FF[choose];source_points=PP[targeted];orig_contact=strict(PP,FF,OWN,target);contacts[label]={'source':sorted(orig_contact),'A':None,'B':None};source_area=area(PP,Ftarget);source_vol=volume(PP,Ftarget)
   assert abs(source_vol)>1e-20 and (source_area>1e-16).all();source_movement=None
   if label=='rest':rest=source_points.copy();center=(source_points.reshape(-1,3).max(0)+source_points.reshape(-1,3).min(0))/2;span=1.4*np.ptp(source_points.reshape(-1,3),axis=0).max()
   source_movement=stat(np.linalg.norm(source_points-rest,axis=2)*1000);scene={'source':base}
   for arm in ('A','B'):
    cand=actual_scene(s,models[arm],turn);P,F,O,pp,dw=cand;scene[arm]=cand;assert np.array_equal(F,FF)and np.array_equal(O,OWN);non=nonlocal_error(s,parts,pp);points=P[targeted];e=np.linalg.norm(points-source_points,axis=2)*1000.;c0=source_points.mean(1);c1=points.mean(1);center_err=np.linalg.norm(c1-c0,axis=1)*1000.;section=np.linalg.norm((points-c1[:,None,:])-(source_points-c0[:,None,:]),axis=2)*1000.;w0=np.linalg.norm(source_points[:,:,None,:]-source_points[:,None,:,:],axis=3).max((1,2));w1=np.linalg.norm(points[:,:,None,:]-points[:,None,:,:],axis=3).max((1,2));werr=abs(w1-w0)*1000.;anchor_error=float(e[controls[arm]].max());tip_error=float(e[[0,-1]].max());source_dist=surface(PP[Ftarget],P[Ftarget]);now=strict(P,F,O,target);new=now-orig_contact;lost=orig_contact-now;contacts[label][arm]={'pairs':sorted(now),'new':sorted(new),'lost':sorted(lost)}
    def count(z):
     own=sum(bool(choose[i]and choose[j])for i,j in z);return {'all':len(z),'own':own,'external':len(z)-own}
    ar=area(P,Ftarget);v=volume(P,Ftarget);deg=int(((ar<=1e-16)&(source_area>1e-16)).sum());same_sign=bool(np.sign(v)==np.sign(source_vol));normal0=np.cross(PP[Ftarget[:,1]]-PP[Ftarget[:,0]],PP[Ftarget[:,2]]-PP[Ftarget[:,0]]);normal1=np.cross(P[Ftarget[:,1]]-P[Ftarget[:,0]],P[Ftarget[:,2]]-P[Ftarget[:,0]]);flipped=int((np.sum(normal0*normal1,axis=1)<=0).sum())
    summary[arm]['poses'][label]={'native_source_diagnostic_not_authored_clip':label!='rest','actual_source_motion':source_movement,'physical_vertex_error':stat(e),'centerline_error':stat(center_err),'section_relative_rail_error':stat(section),'section_max_diameter_error':stat(werr),'physical_surface':source_dist,'native_anchor_max_error_mm':anchor_error,'native_endpoint_max_error_mm':tip_error,'native_nonlocal_pose_max_error_m':non,'native_raw_duplicate_pose_max_error_m':dw,'candidate_new_degenerate_count':deg,'native_signed_volume_sign_same':same_sign,'source_vs_candidate_face_normal_nonpositive_dot_count':flipped,'source_original_strict_contacts':count(orig_contact),'candidate_strict_contacts':count(now),'new_source_relative_strict_contacts':count(new),'removed_source_strict_contacts':count(lost)}
    print(name,arm,label,'RMS',summary[arm]['poses'][label]['physical_vertex_error']['RMS_mm'],'Max',e.max(),'surface',source_dist['bidirectional']['RMS_mm'],'new',len(new),flush=True)
   if label in ('rest','H1'):
    for i,(yaw,pitch)in enumerate(VIEWS):
     cam=Camera(center,span,yaw,pitch,size=(768,768));h0,_,_=raster(cam(PP),FF,cam.size,False);m0=mask(h0,OWN,target);f0=h0>=0
     for arm in ('A','B'):
      P,F,O,*_=scene[arm];h,_,_=raster(cam(P),F,cam.size,False);v=mask(h,O,target);f=h>=0;r0={'pose':label,'yaw_deg':yaw,'pitch_deg':pitch,'owner_overlap':overlap(m0,v),'full_overlap':overlap(f0,f),'owner_contour':contour(m0,v)};summary[arm]['views'].append(r0)
      if label=='rest' and i in (0,2,4,6):images[(i,arm)]=clay(P,F,h,cam)
     if label=='rest' and i in (0,2,4,6):images[(i,'source')]=clay(PP,FF,h0,cam)
    print(name,label,'unseen native views evaluated',len(VIEWS),flush=True)
   print(name,label,'wall',time.monotonic()-t1,flush=True)
  board=Image.new('RGB',(4*330,3*353+58),(244,241,237));dr=ImageDraw.Draw(board);font=lambda n:ImageFont.load_default(size=n);dr.text((8,7),f'{name} actual native curved hair: original vs uniform 12 vs adaptive 12',font=font(24),fill='#234057');dr.text((8,34),'Same original native triangles. Geometry-only full scene; no shader art judgment.',font=font(14),fill='#234057')
  for j,i in enumerate((0,2,4,6)):
   for rr,arm in enumerate(('source','A','B')):
    x=j*330;y=58+rr*353;board.paste(Image.fromarray(images[i,arm]).resize((330,330)),(x,y+23));dr.text((x+4,y+4),f'{arm} | yaw {VIEWS[i][0]}°, pitch {VIEWS[i][1]}°',font=font(15),fill='#234057')
  board.save(d/'private-unseen-native-board.jpg',quality=90);dump(d/'private-source-contact-identity.json',contacts)
  for arm in ('A','B'):
   x=summary[arm];p=x['poses'];vs=summarize_views(x['views']);x['view_aggregate']=vs;x['nonrest_pooled_vertex_RMS_mm']=float(np.sqrt(np.mean([p[k]['physical_vertex_error']['RMS_mm']**2 for k in ('H1','H2','H3')])));x['new_source_relative_contact_occurrences']=sum(y['new_source_relative_strict_contacts']['all']for y in p.values());x['absolute_gates']={'native_export_same_topology_scope_attrs':True,'all_pose_anchors_nonlocal_duplicate_exact':all(y['native_anchor_max_error_mm']<=1e-6 and y['native_endpoint_max_error_mm']<=1e-6 and y['native_nonlocal_pose_max_error_m']<=1e-9 and y['native_raw_duplicate_pose_max_error_m']<=1e-8 for y in p.values()),'all_pose_vertex_RMS_le2_and_max_le5mm':all(y['physical_vertex_error']['RMS_mm']<=2 and y['physical_vertex_error']['max_mm']<=5 for y in p.values()),'all_pose_surface_RMS_le2mm':all(y['physical_surface']['bidirectional']['RMS_mm']<=2 for y in p.values()),'unseen_owner_and_full_silhouette':vs['eligible_owner_view_states']>0 and vs['owner_visible_pooled_iou']>=.95 and vs['owner_visible_worst_eligible_iou']>=.90 and vs['full_silhouette_pooled_iou']>=.98,'all_pose_no_novel_strict_pairs':x['new_source_relative_contact_occurrences']==0,'all_pose_no_new_degenerate_and_orientation':all(y['candidate_new_degenerate_count']==0 and y['native_signed_volume_sign_same']for y in p.values())};x['absolute_pass']=all(x['absolute_gates'].values())
  res[name]={'source_sha256':SOURCES[name]['sha'],'source_original_scope':source_info,'candidate_pair':summary,'private_contact_identity_sha256':sha(d/'private-source-contact-identity.json'),'source_evaluation_elapsed_s':time.monotonic()-t0}
 ar=[r['candidate_pair']['A']['poses']['rest']['physical_vertex_error']['RMS_mm']for r in res.values()];br=[r['candidate_pair']['B']['poses']['rest']['physical_vertex_error']['RMS_mm']for r in res.values()];Amean=float(np.mean(ar));Bmean=float(np.mean(br));cp={}
 for name,r in res.items():
  A=r['candidate_pair']['A'];B=r['candidate_pair']['B'];cp[name]={'source_RMS_noninferior_0p1mm':B['poses']['rest']['physical_vertex_error']['RMS_mm']<=A['poses']['rest']['physical_vertex_error']['RMS_mm']+.1,'source_max_noninferior_0p5mm': B['poses']['rest']['physical_vertex_error']['max_mm']<=A['poses']['rest']['physical_vertex_error']['max_mm']+.5,'owner_pooled_IoU_noninferior_0p005':B['view_aggregate']['owner_visible_pooled_iou']>=A['view_aggregate']['owner_visible_pooled_iou']-.005,'actual_pose_pooled_RMS_noninferior_0p2mm':B['nonrest_pooled_vertex_RMS_mm']<=A['nonrest_pooled_vertex_RMS_mm']+.2,'novel_strict_count_nonincrease':B['new_source_relative_contact_occurrences']<=A['new_source_relative_contact_occurrences'],'B_absolute_all':B['absolute_pass']}
 gates={'two_source_mean_RMS_20pct_and_0p25mm_reduction':Bmean<=.8*Amean and Amean-Bmean>=.25,**{k:all(p[k]for p in cp.values())for k in next(iter(cp.values()))}}
 result={'source_scope':'Known complete original source compression; no blind held geometry, only new cameras/native evaluated diagnostic poses after candidates. No mesh LOD or art claim.','source_results':res,'A_equal_source_rest_vertex_RMS_mm':Amean,'B_equal_source_rest_vertex_RMS_mm':Bmean,'relative_RMS_reduction_fraction':(Amean-Bmean)/Amean,'per_source_comparative_gates':cp,'comparative_gates':gates,'comparison_pass':all(gates.values()),'actual_total_evaluation_s':time.monotonic()-st0};dump(out/'result.json',result);print('FINAL',Amean,Bmean,gates,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('miku');p.add_argument('kimi');p.add_argument('qualification',type=Path);p.add_argument('candidates',type=Path);p.add_argument('out',type=Path);main(p.parse_args())
