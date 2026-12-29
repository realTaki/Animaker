"""Reporting-only recovery from exact original persisted source observations and truncated JSON.
No source model import, render, training, held data, candidate, threshold or solver."""
import hashlib,json,re,datetime
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parent
H=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert H(D/'source-qualification-first-failure.sha256')=='18259a973498c8020829153e71fd4856ea6e62b1510be98925af416a9a2ac02b'
for l in (D/'source-qualification-first-failure.sha256').read_text().splitlines():
 h,p=l.split(maxsplit=1);assert H(D/p)==h
orig=(D/'source-feature-qualification.json').read_text()
assert orig.endswith('"four_function_rank": ')
# Safely complete only the truncated JSON object in memory; derive the omitted
# two booleans independently below and never alter the first output bytes.
pre=json.loads(orig+'null}}')
q=json.loads((D/'pure-source-observations.json').read_text())
train=[r for r in q['rows']if r['split']=='train'];dev=[r for r in q['rows']if r['split']=='development']
scale=np.asarray(q['scale']);X=np.asarray([r['feature']for r in train]);assert np.array_equal(scale,np.maximum(np.ptp(X,axis=0),.005))
pure=['Joyful smile','Natural blink','Closed-lip smile','Calm gaze'];M=[];sec=[]
for i,cl in enumerate(pure):
 r=[a for a in train if a['clip']==cl];a=min(r,key=lambda z:abs(z['source_coeff'][i]-.2));b=min(r,key=lambda z:abs(z['source_coeff'][i]-.8))
 assert abs(a['source_coeff'][i]-.2)<1e-6 and abs(b['source_coeff'][i]-.8)<1e-6
 M.append((np.asarray(b['feature'])-np.asarray(a['feature']))/(b['source_coeff'][i]-a['source_coeff'][i])/scale)
 sec.append(dict(clip=cl,low_time_s=a['time_s'],high_time_s=b['time_s'],low_weight=a['source_coeff'][i],high_weight=b['source_coeff'][i]))
M=np.column_stack(M);sv=np.linalg.svd(M,compute_uv=False);rank=int(np.linalg.matrix_rank(M));cond=float(sv[0]/sv[-1])
assert np.array_equal(sv,np.asarray(pre['standardized_secant_singular_values'])) and rank==pre['rank']and cond==pre['condition']
assert sec==pre['secant_samples']
assert len(train)==pre['train_unique_rows']==21 and len(dev)==pre['pure_development_unique_rows']==20
rows=train+dev;visible=np.max(np.array([r['actual_visible_counts']for r in rows]),axis=(0,1))
assert dict(zip(q['feature_order'],visible.astype(int).tolist()))==pre['actual_visible_max_pixels_per_group']
assert max(r['cache_direct_max_m']for r in rows)==pre['native_cache_full_p_max_error_m']
assert max(r.get('cache_source_owner_diff_fraction',0)for r in rows)==pre['native_cache_owner_disagree_max_fraction']
assert max(r.get('cache_source_feature_max_abs',0)for r in rows)==pre['native_cache_feature_max_abs_error']
g=dict(all_actual_original_group_visible=bool(np.all(visible>0)),native_linear_full_point_cache_exact_enough=bool(pre['native_cache_full_p_max_error_m']<=1e-9),cache_visible_measurement_noninferior=bool(pre['native_cache_owner_disagree_max_fraction']<=.0005 and pre['native_cache_feature_max_abs_error']<=.001),canonical_native_raster_parity=all(r['pass_gate']for r in pre['actual_canonical_parity']),four_function_rank=bool(rank==4 and sv[-1]>=.5 and cond<=50),all_pure_effective_training_and_dev=all(sum(r['clip']==cl for r in train)>=5 and sum(r['clip']==cl for r in dev)>=5 for cl in pure))
for k in pre['gates']:
 if k!='four_function_rank':assert pre['gates'][k]==g[k]
assert sum(g.values())==5 and not g['four_function_rank']
_,_,v=np.linalg.svd(M,full_matrices=False);weak=v[-1].copy()
if weak[2]<0:weak*=-1
a=min([r for r in train if r['clip']==pure[2]],key=lambda r:abs(r['source_coeff'][2]-.2))
b=min([r for r in train if r['clip']==pure[2]],key=lambda r:abs(r['source_coeff'][2]-.8))
motor=['Joy','Blink','ClosedSmile','CalmGaze']
rec=dict(pre,gates=g,qualified=False,no_fit_or_held=True,actual_observations_sha256=H(D/'pure-source-observations.json'),original_first_emission_sha256=H(D/'source-feature-qualification.json'),first_failure_log_sha256=H(D/'source-qualification.log'),first_failure_manifest_sha256=H(D/'source-qualification-first-failure.sha256'),first_resource_receipt=json.loads((D/'source-qualification-resource.json').read_text()),reporting_only_recovery_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),exact_original_persisted_fields_verified=True,original_internal_initializer_and_wall_times_not_emitted=True,actual_diagnosis={'standardized_control_secant_column_norms':dict(zip(motor,np.linalg.norm(M,axis=0).tolist())),'weak_right_singular_vector':dict(zip(motor,weak.tolist())),'ClosedSmile_source_actual_.2_and_.8_visible_mouth_pixel_counts':{str(y):{'low':dict(zip(q['feature_order'][:4],a['actual_visible_counts'][j][:4])),'high':dict(zip(q['feature_order'][:4],b['actual_visible_counts'][j][:4]))}for j,y in enumerate((0,45))}},status='SOURCE QUALIFICATION STOP, rank floor failed. No A/B or held. Numeric source evidence only.')
(D/'source-feature-qualification-recovered.json').write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')
# Original first-hit mask pixels weren't retained because final JSON failed;
# visual reader contains only the exact existing numeric source observations.
img=Image.new('RGB',(1160,760),(248,249,251));d=ImageDraw.Draw(img)
font_path='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
def F(n):
 try:return ImageFont.truetype(font_path,n)
 except:return ImageFont.load_default()
def title(x,y,t,size=19,c=(48,56,67)):d.text((x,y),t,font=F(size),fill=c)
title(36,22,'Q8/e1 actual pure-source qualification | STOP',28)
title(36,60,'Willow original author clips; 21 training / 20 development native rows. No candidate or held.',16)
title(36,105,'Measured singular spectrum (standardized secants)',20)
for i,x in enumerate(sv):
 y=146+i*43;title(36,y+5,f's{i+1}',18)
 d.rectangle((100,y,100+int(80*x),y+24),fill=(55,129,171)if x>=.5 else(208,78,68))
 title(100+int(80*x)+10,y+1,f'{x:.4f}',16)
d.line((140,140,140,140+4*43),fill=(190,82,68),width=2);title(151,317,'Locked minimum 0.5; actual 0.2528',17,(170,60,45))
title(620,105,'Actual weak direction',20)
for i,k in enumerate(motor):
 y=146+i*43;title(620,y+5,k,16)
 d.rectangle((760,y,760+int(abs(weak[i])*300),y+24),fill=(216,100,79)if i==2 else(72,137,174))
 title(770+int(abs(weak[i])*300),y+2,f'{weak[i]:+.4f}',15)
title(36,365,'ClosedSmile: genuine visible source mouth pixels',20)
R=[r for r in train if r['clip']==pure[2]]
for j,yaw in enumerate((0,45)):
 x0=36+j*573;y0=422;title(x0,y0-28,f'Yaw {yaw} degrees; original 512px full-head crop',16)
 for i,k in enumerate(q['feature_order'][:4]):title(x0+140+i*105,y0,k.replace('mouth_','').replace('mandibular_',''),13)
 for k,r in enumerate(R):
  y=y0+34+k*45;title(x0,y,f'weight {r["source_coeff"][2]:.1f}',16)
  for i,n in enumerate(r['actual_visible_counts'][j][:4]):
   d.rectangle((x0+135+i*105,y-4,x0+230+i*105,y+25),fill=(224,232,239))
   d.rectangle((x0+135+i*105,y-4,x0+135+i*105+min(95,int(n*95/222)),y+25),fill=(145,182,202))
   title(x0+146+i*105,y,str(n),16)
title(36,700,'Conclusion: original observation sensitivity insufficient, not a learned-method failure.',18)
img.save(D/'actual-source-qualification-diagnostic.png')
print('Recovery exact; gate',g,'weak control',rec['actual_diagnosis']['weak_right_singular_vector'])
