"""Capture only genuine source pure native trajectories; no fitting or held acquisition."""
import json,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from q8_source import *
tic=time.monotonic();m=Native();s=m.schem
def peak_and_transition(clip,i):
 t=s['clips'][clip]['pure_development_only_native_key_times'];w=[native_profile(m.m,clip,x)[i]for x in t]
 return t,w,next(t[j]+.8*(t[j+1]-t[j]) for j in range(len(t)-1)if w[j]==0 and w[j+1]==1)
# Same native exact source masks vs independent canonical renderer. No held states.
parity=[]
joy_t=peak_and_transition(PURE[0],0)[2];joy_p,_=m.read_actual(PURE[0],joy_t)
for label,p in [('neutral',m.P),('actual_Joy_approach_.8',joy_p)]:
 for yaw in YAW[:2]:
  a,ad,ah=m.render(None,yaw,actual=p);b,bd,bh=m.render(None,yaw,actual=p,canonical=True)
  both=(ah>=0)&(bh>=0);diff=float((a!=b).mean());dep=float(np.abs(ad[both]-bd[both]).mean())
  fa,_=m.features_from_mask(a,yaw);fb,_=m.features_from_mask(b,yaw);ferr=float(abs(fa-fb).max())
  parity.append(dict(state=label,yaw=yaw,owner_class_different_pixels=int((a!=b).sum()),owner_class_diff_fraction=diff,common_depth_MAE_m=dep,feature_max_abs_difference=ferr,pass_gate=diff<=.0005 and dep<=1e-6 and ferr<=.001))
  print('parity',parity[-1],flush=True)
if not all(q['pass_gate']for q in parity):
 write(D/'source-feature-qualification.json',{'scope':'Actual native source-only raster qualification STOP, before pure acquisition','parity':parity,'qualified':False,'no_fit_or_held':True});raise SystemExit(0)
# Deduplicate by source author control vector rounded for duplicate detection, keep earliest
# actual time. Shared neutral recorded once. Genuine decoded author time, not generated pose labels.
rows=[];samples=[]
neutral_f,neutral_cnt,neutral_masks=m.features(np.zeros(4),actual=m.P)
rows.append(dict(split='train',clip='neutral',time_s=None,source_coeff=[0.]*4,feature=neutral_f.tolist(),actual_visible_counts=neutral_cnt.tolist(),actual_full_position_SHA=array_sha(m.P),cache_direct_max_m=0.))
board_data=[('neutral',neutral_masks)]
for i,clip in enumerate(PURE):
 t,w,_=peak_and_transition(clip,i)
 raw={'train':list(t),'development':[]}
 for j in range(len(t)-1):
  if w[j]==w[j+1]:continue
  for split,fs in [('train',[.2,.4,.6,.8]),('development',[.1,.3,.5,.7,.9])]:
   raw[split].extend(t[j]+f*(t[j+1]-t[j])for f in fs)
 used_train=set()
 for split in ('train','development'):
  seen=set()
  for time_s in sorted(raw[split]):
   c=native_profile(m.m,clip,time_s);assert np.all((c>=0)&(c<=1))
   key=tuple(np.rint(c*1e7).astype(int))
   if key==(0,0,0,0)or key in seen or (split=='development'and key in used_train):continue
   seen.add(key)
   if split=='train':used_train.add(key)
   p,_=m.read_actual(clip,time_s);pred=m.points(c);err=float(np.abs(p-pred).max())
   f,cnt,masks=m.features(c,actual=p)
   # First-hit features from cached source decoder must reproduce actual native source semantics.
   cf,_,cm=m.features(c)
   dfrac=max(float((masks[y]!=cm[y]).mean())for y in YAW[:2])
   fe=float(abs(cf-f).max())
   rows.append(dict(split=split,clip=clip,time_s=float(time_s),source_coeff=c.tolist(),feature=f.tolist(),actual_visible_counts=cnt.tolist(),actual_full_position_SHA=array_sha(p),cache_direct_max_m=err,cache_source_owner_diff_fraction=dfrac,cache_source_feature_max_abs=fe))
   if split=='train'and abs(c[i]-1)<1e-7:board_data.append((clip+' native peak',masks))
 print(clip,sum(r['clip']==clip and r['split']=='train'for r in rows),sum(r['clip']==clip and r['split']=='development'for r in rows),flush=True)
train=[r for r in rows if r['split']=='train'];dev=[r for r in rows if r['split']=='development']
X=np.array([r['feature']for r in train]);scale=np.maximum(np.ptp(X,axis=0),.005);cols=[];sec=[]
for i,clip in enumerate(PURE):
 rr=[r for r in train if r['clip']==clip]
 a=min(rr,key=lambda r:abs(r['source_coeff'][i]-.2));b=min(rr,key=lambda r:abs(r['source_coeff'][i]-.8))
 assert abs(a['source_coeff'][i]-.2)<1e-6 and abs(b['source_coeff'][i]-.8)<1e-6
 cols.append((np.asarray(b['feature'])-np.asarray(a['feature']))/(b['source_coeff'][i]-a['source_coeff'][i])/scale)
 sec.append({'clip':clip,'low_time_s':a['time_s'],'high_time_s':b['time_s'],'low_weight':a['source_coeff'][i],'high_weight':b['source_coeff'][i]})
M=np.column_stack(cols);sv=np.linalg.svd(M,compute_uv=False);rank=int(np.linalg.matrix_rank(M));cond=float(sv[0]/sv[-1])if sv[-1]>0 else None
visible=np.max(np.array([r['actual_visible_counts']for r in train+dev]),axis=(0,1));qerr=max(r['cache_direct_max_m']for r in rows);merr=max(r.get('cache_source_owner_diff_fraction',0)for r in rows);ferr=max(r.get('cache_source_feature_max_abs',0)for r in rows)
gate=dict(all_actual_original_group_visible=bool(np.all(visible>0)),native_linear_full_point_cache_exact_enough=qerr<=1e-9,cache_visible_measurement_noninferior=merr<=.0005 and ferr<=.001,canonical_native_raster_parity=all(q['pass_gate']for q in parity),four_function_rank=rank==4 and sv[-1]>=.5 and cond is not None and cond<=50,all_pure_effective_training_and_dev=all(sum(r['clip']==cl for r in train)>=5 and sum(r['clip']==cl for r in dev)>=5 for cl in PURE))
observed={'scope':'Actual genuine author pure native clip samples only. No manufactured training blends, future held clip, A inverse or B training. Fixed 72 owner-mask feature vectors.', 'source_sha256':SOURCE_SHA,'feature_order':m.names,'input_yaws':list(YAW[:2]),'head_pixel_area':{str(y):m.neutral_area[y]for y in YAW[:2]},'scale':scale.tolist(),'rows':rows}
write(D/'pure-source-observations.json',observed)
out={'scope':'Actual source-only pure clip feature/rank qualification, no candidate or held.', 'source_sha256':SOURCE_SHA,'prelock_sha256':H(D/'SOURCE-QUAL-PREFREEZE.sha256'),'actual_source_owner_count':len(m.part_names),'actual_original_raw_V':len(m.P),'actual_original_T':len(m.F),'actual_changed_raw_P_rows':int(m.changed.sum()),'actual_changed_source_faces':int(m.changed_faces.sum()),'actual_cropped_face_counts':{str(y):len(m.views[y]['F'])for y in YAW},'actual_input_head_pixel_area':observed['head_pixel_area'],'actual_canonical_parity':parity,'native_cache_full_p_max_error_m':qerr,'native_cache_feature_max_abs_error':ferr,'native_cache_owner_disagree_max_fraction':merr,'actual_visible_max_pixels_per_group':dict(zip(m.names,visible.astype(int).tolist())),'train_unique_rows':len(train),'pure_development_unique_rows':len(dev),'secant_samples':sec,'standardized_secant_singular_values':sv.tolist(),'rank':rank,'condition':cond,'descriptive_per_feature_single_pixel_bound_max_standardized':max(float(np.max(1/m.neutral_area[y]/scale[j*36:(j+1)*36])) for j,y in enumerate(YAW[:2])),'gates':gate,'qualified':all(gate.values()),'actual_observations_sha256':H(D/'pure-source-observations.json'),'source_decoder_initialization_s':m.init_seconds,'wall_s':time.monotonic()-tic,'no_fit_or_held':True}
write(D/'source-feature-qualification.json',out)
# Actual source-owned first-hit semantic class board solely of genuine pure source samples.
palette=np.array([[230,230,230],[77,77,77],[220,95,92],[220,151,180],[244,220,186],[150,69,80],[238,242,247],[72,136,197],[111,90,150],[186,121,74],[238,242,247],[72,136,197],[111,90,150],[186,121,74],[178,184,193]],np.uint8)
W=256;board=Image.new('RGB',(W*2,len(board_data)*(W+22)),(245,245,245));d=ImageDraw.Draw(board)
for i,(label,views)in enumerate(board_data):
 d.text((5,i*(W+22)+4),label,fill=(0,0,0))
 for j,yaw in enumerate(YAW[:2]):board.paste(Image.fromarray(palette[(views[yaw]+1)]).resize((W,W)),(j*W,i*(W+22)+22))
board.save(D/'actual-pure-source-semantic-board.jpg',quality=90)
print(json.dumps({k:v for k,v in out.items()if k not in ('actual_canonical_parity','secant_samples')},indent=2),flush=True)
