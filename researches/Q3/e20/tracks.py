"""Source-free actual raster correspondence hypotheses, no native geometry/depth or D truth read."""
from pathlib import Path
import sys,json,hashlib,itertools,collections,math,os
import numpy as np
from PIL import Image,ImageDraw,ImageFont
H=Path(__file__).resolve().parent;D=Path(os.environ['ANIMAKE_D_REPLAY']).resolve(strict=True);E=Path(os.environ['ANIMAKE_E16_REPLAY']).resolve(strict=True);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();cfg=json.loads((E/'train/camera.json').read_text());dr=json.loads((D/'prepared/receipt.json').read_text());assert sha(D/'prepared/safe-visible-mask.npz')==dr['safe_mask_sha256'];z=np.load(D/'prepared/safe-visible-mask.npz',allow_pickle=False);m=z['mask'];lab=z['labels'];safe=z['safe_target'];assert int(safe.sum())==640;K=cfg['K'];N=128;span=cfg['span_m'];px=span/N;target=np.asarray(cfg['target_m']);views=cfg['train_views'];axes=np.asarray([c['axes_right_up_back']for c in views]);R=[];ir=json.loads((D/'inference/inference-receipt.json').read_text());assert ir['actual_inferences']==6
for i,q in enumerate(ir['rows'],1):
 f=D/'inference'/f'depth-{i}.npz';assert sha(f)==q['output_sha256'];R.append(np.load(f,allow_pickle=False)['relative_depth'])
R=np.asarray(R);assert R.shape==(6,128,128) and np.isfinite(R).all();I=[];gray=[]
for i,h in enumerate(dr['actual_source_rgb_tile_sha256'],1):
 f=D/'prepared'/f'rgb-{i}.png';assert sha(f)==h;im=np.array(Image.open(f).convert('RGB'));assert im.shape==(512,512,3);I.append(im);gray.append(im.mean(2))

def project(P,c):
 q=(P-target)@np.asarray(c['axes_right_up_back']).T;return np.c_[N/2+q[:,0]/px,N/2-q[:,1]/px,q[:,2]]
# Reflect actual source-free 2D geometry only; no mesh or native camera-depth reads.
g=(np.arange(N)+.5)/N-.5;P=np.stack(np.meshgrid(g,g,g,indexing='ij'),-1).reshape(-1,3)*span+target;flat=np.arange(len(P))
for i,c in enumerate(views):
 q=project(P,c);x=np.floor(q[:,0]).astype(int);y=np.floor(q[:,1]).astype(int);v=(x>=0)&(x<N)&(y>=0)&(y<N);keep=np.zeros(len(P),bool);keep[v]=m[i,y[v],x[v]];P=P[keep];flat=flat[keep]
assert len(P)>0;V=np.zeros((len(P),K+2),np.int16);look=[]
for i,c in enumerate(views):
 q=project(P,c);x=np.floor(q[:,0]).astype(int);y=np.floor(q[:,1]).astype(int);pix=y*N+x;order=np.lexsort((flat,-q[:,2],pix));ix=order[np.r_[True,np.diff(pix[order])!=0]];hit=np.full((N,N),-1,np.int32);hit[y[ix],x[ix]]=ix;look.append(hit);l=lab[i,y[ix],x[ix]];ok=(l==K+1)|safe[i,y[ix],x[ix]];np.add.at(V,(ix[ok],l[ok]),1)
look=np.array(look);mode=np.argmax(V,axis=1);sel=np.flatnonzero((mode>=1)&(mode<=K));L=mode[sel];ref=np.full(len(P),-1,np.int32);ref[sel]=np.arange(len(sel));previous=np.load(D/'qualification/A-safe-support.npz',allow_pickle=False);pr=(previous['labels']>=1)&(previous['labels']<=K);assert np.array_equal(P[sel],previous['points'][pr])and np.array_equal(L,previous['labels'][pr]);# exact prior source-free support, not native 3D
obs=[];descriptors=[];feat_stats=[]
for v in range(6):
 ys,xs=np.nonzero(safe[v]);n=len(ys);pro=0;std_count=0;o_count=0
 for y,x in zip(ys,xs):
  h=look[v,y,x];g=lab[v,y,x]
  if h<0 or mode[h]!=g:continue
  pro+=1;yy,xx=4*y+2,4*x+2
  if yy<5 or xx<5 or yy+5>=512 or xx+5>=512:continue
  patch=gray[v][yy-5:yy+6,xx-5:xx+6].astype(float).ravel();sd=float(patch.std());q=patch-patch.mean();norm=np.linalg.norm(q)
  if sd<6 or norm<=1e-12:continue
  std_count+=1;descriptor=q/norm;obs.append((v,int(y),int(x),int(g),int(h),float(R[v,y,x]),sd));descriptors.append(descriptor);o_count+=1
 feat_stats.append({'view':v+1,'native_safe_target_pixels':n,'source_free_same_modal_proxy_pixels':pro,'valid_local_texture_descriptor_pixels':o_count,'rejected_low_texture_or_margin':pro-o_count})
O=H/'tracks';assert not O.exists();O.mkdir(mode=0o700);obs=np.asarray(obs,float).reshape(-1,7);Dsc=np.asarray(descriptors,float).reshape(-1,121);assert len(obs)==len(Dsc);threshold=math.sqrt(.6);Y=obs[:,1].astype(int);G=obs[:,3].astype(int);yaw=[v['yaw_deg']for v in views];byview=[np.flatnonzero(obs[:,0]==i)for i in range(6)];obs_match=[];pair_stats=[];global_bestflags=collections.Counter()

def sep(a,b):return min((a-b)%360,(b-a)%360)
def select_best(rowdist,candidates):
 if len(candidates)==0:return None,'empty'
 d=rowdist[candidates];o=np.argsort(d,kind='stable');j=int(o[0]);best=float(d[j]);sec=float(d[o[1]])if len(o)>1 else None
 if best>threshold:return None,'distance'
 if sec is not None and (sec-best<=1e-12 or sec<=1e-12):return None,'tie'
 if sec is not None and best/sec>.8:return None,'ratio'
 return (int(candidates[j]),best,best/sec if sec else None), 'single' if sec is None else 'ratio_pass'
for i,j in itertools.combinations(range(6),2):
 angle=sep(yaw[i],yaw[j]);st={'views':[i+1,j+1],'baseline_deg':angle,'eligible_angular_pair':45<=angle<=120,'left_observations':len(byview[i]),'right_observations':len(byview[j])}
 if not st['eligible_angular_pair']:pair_stats.append(st);continue
 A=byview[i];B=byview[j];dist=np.sqrt(np.maximum(0,2-2*Dsc[A]@Dsc[B].T));permit=(G[A,None]==G[B][None,:])&(np.abs(Y[A,None]-Y[B][None,:])<=1);bm={};bn={};cnt=collections.Counter();st['epipolar_same_target_candidate_pairs']=int(permit.sum())
 for r,a in enumerate(A):
  q,w=select_best(dist[r],np.flatnonzero(permit[r]));cnt['left_'+w]+=1
  if q is not None:bm[r]=q
 for c,b in enumerate(B):
  q,w=select_best(dist[:,c],np.flatnonzero(permit[:,c]));cnt['right_'+w]+=1
  if q is not None:bn[c]=q
 st['selection_attrition']=dict(cnt);mut=0;proxy_ok=0;links=[]
 for r,(c,d,x)in bm.items():
  if c not in bn or bn[c][0]!=r:continue
  mut+=1;a=int(A[r]);b=int(B[c]);assert G[a]==G[b]
  if int(obs[a,4])!=int(obs[b,4]):continue
  proxy_ok+=1;obs_match.append((a,b,d,x,bn[c][2]));links.append([a,b])
 st['reciprocal_appearance_epipolar_pairs']=mut;st['reciprocal_and_same_proxy_pairs']=proxy_ok;pair_stats.append(st)

# Candidate tracks: connected reciprocal components by source-free voxel. Every retained observation unique per camera.
byproxy=collections.defaultdict(list)
for a,b,d,r1,r2 in obs_match:byproxy[int(obs[a,4])].append((a,b,d,r1,r2))
track=[];rejects=collections.Counter();track_stats=[]
for h,edges in sorted(byproxy.items()):
 A=collections.defaultdict(set)
 for a,b,*_ in edges:A[a].add(b);A[b].add(a)
 unseen=set(A);cc=[]
 while unseen:
  root=min(unseen);unseen.remove(root);todo=[root];p=[]
  while todo:
   u=todo.pop();p.append(u)
   for v in sorted(A[u]):
    if v in unseen:unseen.remove(v);todo.append(v)
  cc.append(sorted(p))
 cc.sort(key=lambda q:(-len(q),q));Q=cc[0];n=len(Q)
 if n<3:rejects['under3_camera_component']+=1;continue
 if len(cc)>1 and len(cc[1])==n:rejects['ambiguous_largest_track']+=1;continue
 vs=obs[Q,0].astype(int);yy=obs[Q,1];xx=obs[Q,2];ids=obs[Q,3].astype(int);assert len(set(vs))==n and len(set(ids))==1;baseline=max(sep(yaw[i],yaw[j])for i,j in itertools.combinations(vs,2)if sep(yaw[i],yaw[j])<180)
 if baseline<45:rejects['baseline']+=1;continue
 M=np.stack([axes[v,k]for v in vs for k in (0,1)]);b=np.stack([(xx+.5-N/2)*px,(N/2-yy-.5)*px],axis=1).ravel();sol,_,rank,ss=np.linalg.lstsq(M,b,rcond=None);cond=float(ss[0]/ss[-1]);pos=target+sol;reprojection=np.linalg.norm((M@sol-b).reshape(-1,2),axis=1)/px
 if rank!=3 or cond>10:rejects['triangulation_rank_condition']+=1;continue
 if float(reprojection.max())>1:rejects['max_reprojection_gt1px']+=1;continue
 inside=True
 for i,c in enumerate(views):
  q=project(pos[None],c)[0];x,y=np.floor(q[:2]).astype(int)
  if not(0<=x<N and 0<=y<N and m[i,y,x]):inside=False;break
 if not inside:rejects['triangulated_outside_silhouette']+=1;continue
 track.append({'id':len(track)+1,'proxy_flat_voxel_index':int(flat[h]),'observations':Q,'same_visible_target_id':int(ids[0]),'distinct_camera_count':n,'camera_baseline_max_deg':float(baseline),'triangulation_rank':int(rank),'triangulation_condition':cond,'max_reprojection_px':float(reprojection.max()),'mean_reprojection_px':float(reprojection.mean()),'source_free_triangulated_position_m':pos.tolist(),'source_free_proxy_position_m':P[h].tolist(),'triangulated_vs_proxy_mm':float(np.linalg.norm(pos-P[h])*1000),'selected_reciprocal_pair_count':sum(a in Q and b in Q for a,b,*_ in edges)})

# Pre-identifiability footprints and joint physical gauge, no metric truth.
normal=[];qrel=[];anchor_count=[];graph=np.zeros((6,6),int)
for i in range(6):
 v=R[i][m[i]];p10,p90=np.quantile(v,[.1,.9]);med=np.median(v);sp=float(p90-p10);assert sp>1e-12;normal.append({'view':i+1,'raw_native_mask_p10':float(p10),'raw_native_mask_p90':float(p90),'raw_native_mask_median':float(med),'raw_native_mask_spread':sp});qrel.append((R[i]-med)/sp)
qrel=np.array(qrel);tracks=[t['observations']for t in track]
for t in tracks:
 vs=[int(obs[x,0])for x in t]
 for i,j in itertools.combinations(vs,2):graph[i,j]+=1;graph[j,i]+=1
for i in range(6):
 ii=[j for t in tracks for j in t if int(obs[j,0])==i];vals=np.array([obs[j,5]for j in ii]);sp=float(np.quantile(vals,.9)-np.quantile(vals,.1))/normal[i]['raw_native_mask_spread']if len(vals)>1 else 0.;anchor_count.append({'view':i+1,'accepted_track_observations':len(ii),'native_safe_pixels':int(safe[i].sum()),'safe_target_coverage':len(ii)/max(1,int(safe[i].sum())),'relative_scalar_spread_track_vs_native_mask':sp})
def connectivity(g):
 seen={0};q=[0]
 while q:
  i=q.pop()
  for j in np.flatnonzero(g[i]>0):
   if int(j)not in seen:seen.add(int(j));q.append(int(j))
 return len(seen)==6

def design(track_ids):
 blocks=[];const=[];sizes=[]
 for tid in track_ids:
  T=tracks[tid];parts=[];bb=[];n=len(T);w=np.sqrt(1/(n*(n-1)/2))
  for a,b in itertools.combinations(T,2):
   i,y,x=obs[a,:3];j,yj,xj=obs[b,:3];i,j=int(i),int(j);x,y=int(x),int(y);xj,yj=int(xj),int(yj);A=np.zeros((3,12));A[:,2*i]=axes[i,2]*qrel[i,y,x]*span;A[:,2*i+1]=axes[i,2]*span;A[:,2*j]=-axes[j,2]*qrel[j,yj,xj]*span;A[:,2*j+1]=-axes[j,2]*span;u=axes[i,0]*(x+.5-N/2)*px+axes[i,1]*(N/2-y-.5)*px;v=axes[j,0]*(xj+.5-N/2)*px+axes[j,1]*(N/2-yj-.5)*px;parts.append(A*w/px);bb.append((u-v)*w/px)
  blocks.extend(parts);const.extend(bb);sizes.append(len(parts))
 return np.concatenate(blocks,axis=0)if blocks else np.empty((0,12)),np.concatenate(const)if const else np.empty(0),sizes
A,b,sizes=design(range(len(tracks)));s=np.linalg.svd(A,compute_uv=False);rank=int(np.linalg.matrix_rank(A))if len(A)else 0;cond=float(s[0]/s[-1])if rank==12 and s[-1]>0 else None;gates={'all_six_connected':connectivity(graph),'every_view_ge8_anchors':all(v['accepted_track_observations']>=8 for v in anchor_count),'every_view_anchor_depth_spread_ge10pct':all(v['relative_scalar_spread_track_vs_native_mask']>=.10 for v in anchor_count),'joint_matrix_rank12_condition_le100':rank==12 and cond is not None and cond<=100};
# Leave-one-out identifiability is checked before any solve; no regularization to conceal disconnected/weak gauge.
checks=[]
for tid in range(len(tracks)):
 keep=[j for j in range(len(tracks))if j!=tid];aa,bb,_=design(keep);rr=int(np.linalg.matrix_rank(aa))if len(aa)else 0;ss=np.linalg.svd(aa,compute_uv=False);cc=float(ss[0]/ss[-1])if rr==12 and ss[-1]>0 else None;G0=np.zeros((6,6),int);n=[];spread=[]
 for tr in keep:
  vs=[int(obs[j,0])for j in tracks[tr]]
  for i,j in itertools.combinations(vs,2):G0[i,j]+=1;G0[j,i]+=1
 for i in range(6):
  ii=[j for tr in keep for j in tracks[tr]if int(obs[j,0])==i];v=np.array([obs[j,5]for j in ii]);n.append(len(ii));spread.append(float(np.quantile(v,.9)-np.quantile(v,.1))/normal[i]['raw_native_mask_spread']if len(v)>1 else 0.)
 checks.append({'left_out_track':tid+1,'rank':rr,'condition':cc,'connected':connectivity(G0),'anchors_each_view':n,'relative_spread_each_view':spread,'pass':bool(rr==12 and cc<=100 and connectivity(G0)and min(n)>=7 and min(spread)>=.08)})
gates['all_leave_one_track_out_identifiable']=len(checks)>0 and all(q['pass']for q in checks)
res={'schema':'Q3-e20-source-free-correspondence-identifiability-v1','source_safe_mask_sha256':dr['safe_mask_sha256'],'original_same_source_free_proxy_targets_exact':True,'saved_D_inference_receipt_sha256':sha(D/'inference/inference-receipt.json'),'camera_sha256':sha(E/'train/camera.json'),'descriptor_thresholds':{'patch_source_rgb_pixels':11,'std_min_gray':6,'patch_descriptor_l2_max':threshold,'reciprocal_ratio_max':.80,'epipolar_row_tolerance_128px':1,'pair_baseline_deg':[45,120]},'native_safe_target_pixel_total':int(safe.sum()),'feature_stats':feat_stats,'pair_stats':pair_stats,'total_epipolar_same_target_pairs':sum(x.get('epipolar_same_target_candidate_pairs',0)for x in pair_stats),'total_mutual_descriptor_pairs':sum(x.get('reciprocal_appearance_epipolar_pairs',0)for x in pair_stats),'total_mutual_same_proxy_pairs':len(obs_match),'unique_proxy_track_candidates':len(byproxy),'rejected_proxy_tracks':dict(rejects),'accepted_source_free_tracks':track,'accepted_track_count':len(track),'overlap_graph':graph.tolist(),'view_anchor_coverage_and_relative_spread':anchor_count,'normalization_from_observed_D_foreground_only':normal,'joint_design_rows':len(A),'joint_design_rank':rank,'joint_singular_values':s.tolist(),'joint_condition':cond,'LOTO_pre_fit_checks':checks,'identifiability_gates':gates,'identifiable_for_B_fit':all(gates.values()),'source_truth_depth_read':False,'scope':'Proxy-seeded reciprocal patch correspondences under visible target IDs are hypotheses, not verified actual native surface correspondences. No hidden/source native depth, no fitted metric or held truth read.'};(O/'correspondence-receipt.json').write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n');np.savez_compressed(O/'source-free-gauge-system.npz',observations=obs,descriptor_unit_vectors=Dsc,design=A,constant=b,raw_relative=R,normalized_relative=qrel);print('tracks receipt',sha(O/'correspondence-receipt.json'),'feature',feat_stats,'possible pair',res['total_epipolar_same_target_pairs'],'mutual',res['total_mutual_descriptor_pairs'],'same proxy',res['total_mutual_same_proxy_pairs'],'proxy tracks',len(byproxy),'candidate accepted',len(track),'rejects',dict(rejects),'rank',rank,'gates',gates,flush=True)
# Actual measured source-safe observation figure, color tiny selected target pixels. No source native depth/geometry.
S=260;gap=10;W=3*(S+gap)+gap;Y=2*(S+gap)+230;im=Image.new('RGB',(W,Y),'#f5f3ee');dd=ImageDraw.Draw(im);font='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';F=ImageFont.truetype(font,20);sm=ImageFont.truetype(font,14);dd.text((gap,8),'Q3/e20 — Source-free cross-view correspondence gate',font=F,fill='#263d52');dd.text((gap,39),'Green: valid target descriptor; yellow: reciprocal matching; red: accepted 3+ view track.',font=sm,fill='#263d52');mutual_nodes=set(j for a,b,*_ in obs_match for j in (a,b));accepted_nodes=set(j for t in track for j in t['observations']);obs_index={tuple(map(int,q[:3])):i for i,q in enumerate(obs)}
for i in range(6):
 a=Image.fromarray(I[i]).resize((S,S),Image.Resampling.LANCZOS);d=ImageDraw.Draw(a);ys,xs=np.nonzero(safe[i]);
 for y,x in zip(ys,xs):
  j=obs_index.get((i,int(y),int(x)));col=(190,190,205)if j is None else (33,177,105);rad=1
  if j in mutual_nodes:col=(240,190,30);rad=2
  if j in accepted_nodes:col=(215,45,50);rad=2
  qx=(x+.5)*S/N;qy=(y+.5)*S/N;d.ellipse((qx-rad,qy-rad,qx+rad,qy+rad),fill=col)
 y0=63+(i//3)*(S+gap);x0=gap+(i%3)*(S+gap);im.paste(a,(x0,y0));dd.text((x0+3,y0+4),f'{yaw[i]:g}°',font=sm,fill='#263d52')
q=63+2*(S+gap)+10;dd.text((gap,q),f'Safe target pixels {int(safe.sum())}   |   valid descriptors {len(obs)}',font=sm,fill='#263d52');dd.text((gap,q+27),f'Epipolar candidates {res["total_epipolar_same_target_pairs"]}   →   reciprocal {res["total_mutual_descriptor_pairs"]}   →   same proxy {len(obs_match)}',font=sm,fill='#263d52');dd.text((gap,q+54),f'Accepted triangulated tracks (3+ views): {len(track)}   |   joint rank {rank}/12',font=F,fill='#263d52');dd.text((gap,q+88),'All observability/conditioning gates pass'if res['identifiable_for_B_fit']else 'Abstain if correspondences cannot identify a metric cross-view gauge.',font=sm,fill='#263d52');im.save(O/'actual-correspondence-audit.jpg',quality=94,optimize=True)
