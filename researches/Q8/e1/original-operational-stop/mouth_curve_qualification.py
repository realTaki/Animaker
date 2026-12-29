"""Source-only one additional prospective measurement on original 41 pure native rows.
No re-fit, no held frame, no original 72 feature recomputation or source edit."""
from q8_source import *
from PIL import Image,ImageDraw,ImageFont
import time,json
tic=time.monotonic()
original=js(D/'pure-source-observations.json');phase1=js(D/'source-feature-qualification-recovered.json')
assert H(D/'PHASE1-STOP-SHA256SUMS')=='0df208ca78c8c5595b06932dfdf0d0b170e179e8eb988f82b28c0f686b27496f'
assert H(D/'pure-source-observations.json')==phase1['actual_observations_sha256']=='1fc8e7006c97032d381d92483b8b77598dc07b916b00d5f3284f9e609e895bfe'
assert not phase1['qualified']
m=Native()
z,_,_=m.render(np.zeros(4),0,actual=m.P)
mouth_group=np.isin(z,[1,2,4])
y,x=np.where(mouth_group)
def stop(reason,**extra):
 r={'scope':'Actual source-only additional mouth curve measurement; original 72 and STOP immutable, no candidate or held.','source_sha256':SOURCE_SHA,'original_stop_sha256':H(D/'PHASE1-STOP-SHA256SUMS'),'amendment_lock_sha256':H(D/'MOUTH-CURVE-PREFREEZE.sha256'),'qualified':False,'stop_reason':reason,'wall_s':time.monotonic()-tic,**extra}
 write(D/'mouth-curve-qualification.json',r);print(json.dumps(r,indent=2),flush=True);raise SystemExit(0)
if len(x)==0:stop('no actual neutral visible mouth support in existing front')
bbox=[int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)]
old=m.views[0]['camera'];meanx=(bbox[0]+bbox[2])/2;meany=(bbox[1]+bbox[3])/2
target=old.target+(meanx-SIZE/2)*SPAN/SIZE*old.axes[0]+(SIZE/2-meany)*SPAN/SIZE*old.axes[1]
width_crop=2*max(bbox[2]-bbox[0],bbox[3]-bbox[1])*SPAN/SIZE
cam=Camera(target,width_crop,0,0,size=(SIZE,SIZE))
q0=cam(m.P);dq=np.array([cam(m.P+b)-q0 for b in m.B])
lo=q0+np.minimum(dq,0).sum(0);hi=q0+np.maximum(dq,0).sum(0)
sel=np.flatnonzero((lo[m.F][:,:,:2].min(1)<=SIZE+.5+1e-7).all(1)&(hi[m.F][:,:,:2].max(1)>=-.5-1e-7).all(1))
verts=np.unique(m.F[sel]);F=np.searchsorted(verts,m.F[sel]).astype(np.int32);group=m.groupid[sel]
assert np.array_equal(verts[F],m.F[sel])
# Coverage fail closed: all physical source mouth group 1/2/4 triangles'
# actual projected vertex bounds lie inside this fixed crop, a conservative
# proof of absence of potential cropping of visible support.
mouth_vertices=np.unique(m.F[np.isin(m.groupid,[1,2,4])])
assert len(mouth_vertices)>0
def crop(p,canonical=False):
 qq=np.ascontiguousarray(cam(p[verts]),np.float64)
 if canonical:
  h,_,dep=raster(qq,F,(SIZE,SIZE),one_sided=False);ids=np.full((SIZE,SIZE),-1,np.int32);ok=h>=0;ids[ok]=group[h[ok]];return ids,dep
 dep=np.full((SIZE,SIZE),-np.inf,np.float64);hit=np.full((SIZE,SIZE),-1,np.int32);ids=hit.copy()
 m.r(SIZE,qq.ctypes.data,F.ctypes.data,len(F),group.ctypes.data,dep.ctypes.data,hit.ctypes.data,ids.ctypes.data)
 return ids,dep
neutral,nd=crop(m.P);reference,rd=crop(m.P,True);both=(neutral>=0)&(reference>=0);parity={'different_pixels':int((neutral!=reference).sum()),'difference_fraction':float((neutral!=reference).mean()),'common_depth_MAE_m':float(np.abs(nd[both]-rd[both]).mean())}
parity['pass']=bool(parity['difference_fraction']<=.0005 and parity['common_depth_MAE_m']<=1e-6)
if not parity['pass']:stop('actual additional crop canonical parity failed',actual_neutral_bbox_full512=bbox,actual_crop_camera=cam.describe(),parity=parity)
ny,nx=np.where(neutral==4)
if len(nx)==0:stop('no visible neutral mandibular ink in fixed crop',actual_neutral_bbox_full512=bbox,actual_crop_camera=cam.describe(),parity=parity)
xmin=float(nx.min()+.5);xmax=float(nx.max()+.5);width=xmax-xmin
if width<32:stop('neutral visible mandibular ink extent <32px',actual_neutral_bbox_full512=bbox,actual_crop_camera=cam.describe(),actual_ink_extent_width_px=width,parity=parity)
centres=xmin+np.array([.25,.5,.75])*width;half=.03*width
def measure(z):
 y,x=np.where(z==4);n=[];v=[]
 for c in centres:
  a=abs(x+.5-c)<=half;n.append(int(a.sum()));v.append(float(np.median(y[a]+.5))if a.any()else None)
 value=(.5*(v[0]+v[2])-v[1])/width if all(x is not None for x in v)else None
 return value,n,v
base,n0,v0=measure(neutral)
if base is None:stop('neutral fixed source ink window missing',actual_neutral_bbox_full512=bbox,actual_crop_camera=cam.describe(),actual_ink_extent_width_px=width,actual_neutral_window_counts=n0)
rows=[];images=[('Neutral',neutral,v0)]
for r in original['rows']:
 c=np.asarray(r['source_coeff']);p=m.P if r['clip']=='neutral'else m.read_actual(r['clip'],r['time_s'])[0]
 assert array_sha(p)==r['actual_full_position_SHA'] # exact actual original representation at same source time
 if r['clip']=='neutral':zz=neutral
 else:zz,_=crop(p)
 val,n,v=measure(zz)
 pp=cam(p[mouth_vertices])[:,:2];proj_lo=pp.min(0);proj_hi=pp.max(0);inside=bool(np.all(proj_lo>=0.) and np.all(proj_hi<=SIZE))
 roi=np.isin(zz,[1,2,4]);touch=bool(roi[0].any()or roi[-1].any()or roi[:,0].any()or roi[:,-1].any())
 rows.append(dict(split=r['split'],clip=r['clip'],time_s=r['time_s'],source_coeff=r['source_coeff'],exact_original_full_position_SHA=r['actual_full_position_SHA'],mouth_curve_observation=val,visible_window_counts=n,median_ink_y=v,projected_original_mouth_geometry_min_px=proj_lo.tolist(),projected_original_mouth_geometry_max_px=proj_hi.tolist(),complete_conservative_projection_inside=inside,visible_mouth_touches_crop_boundary=touch,qualified=val is not None and inside and not touch))
 if r['split']=='train'and r['clip']=='Closed-lip smile'and (abs(c[2]-.2)<1e-6 or abs(c[2]-.8)<1e-6):images.append((r['clip']+' '+str(round(c[2],2)),zz,v))
assert len(rows)==41
common=dict(source_sha256=SOURCE_SHA,original_stop_sha256=H(D/'PHASE1-STOP-SHA256SUMS'),original_72_measurement_sha256=H(D/'pure-source-observations.json'),amendment_lock_sha256=H(D/'MOUTH-CURVE-PREFREEZE.sha256'),actual_neutral_bbox_full512=bbox,actual_crop_camera=cam.describe(),actual_crop_face_count=len(F),actual_neutral_ink_xmin_xmax=[xmin,xmax],actual_ink_extent_width_px=width,actual_fixed_windows_centres_px=centres.tolist(),actual_fixed_window_halfwidth_px=float(half),actual_neutral_window_counts=n0,actual_neutral_median_ink_y=v0,actual_neutral_curve_observation=base,actual_neutral_crop_canonical_parity=parity,actual_pure_rows=len(rows),actual_supported_rows=sum(r['qualified']for r in rows),actual_missing_window_rows=sum(r['mouth_curve_observation']is None for r in rows),actual_crop_coverage_fail_rows=sum(not r['complete_conservative_projection_inside']or r['visible_mouth_touches_crop_boundary']for r in rows),extra_actual_source_crop_renders=len(rows),extra_neutral_baseline_full_view_derivation_renders=1)
write(D/'mouth-curve-source-observations.json',{'scope':'Only extra actual crop measurement from same source pure rows, original 72 untouched, no held.',**common,'rows':rows})
gate={'actual_neutral_visible_ink_width_and_windows':True,'actual_neutral_crop_canonical_parity':True,'all_41_actual_source_rows_supported':all(r['qualified']for r in rows)}
out=dict(scope='Actual additional single source-only visible mouth-curve measurement; no A/B or held.',**common,extra_mouth_observation_sha256=H(D/'mouth-curve-source-observations.json'),original72_rank=phase1['rank'],original72_singular_values=phase1['standardized_secant_singular_values'],original72_condition=phase1['condition'],original72_unchanged=True)
if gate['all_41_actual_source_rows_supported']:
 x=np.array([r['mouth_curve_observation']for r in rows]);scale=max(float(np.ptp(x[[r['split']=='train'for r in rows]])),.005)
 oldscale=np.asarray(original['scale']);cols=[]
 for i,cl in enumerate(PURE):
  rr=[(o,r)for o,r in zip(original['rows'],rows)if o['split']=='train'and o['clip']==cl]
  a=min(rr,key=lambda x:abs(x[0]['source_coeff'][i]-.2));b=min(rr,key=lambda x:abs(x[0]['source_coeff'][i]-.8));diff=b[0]['source_coeff'][i]-a[0]['source_coeff'][i]
  oldcol=(np.asarray(b[0]['feature'])-np.asarray(a[0]['feature']))/diff/oldscale
  new=(b[1]['mouth_curve_observation']-a[1]['mouth_curve_observation'])/diff/scale
  cols.append(np.r_[oldcol,new])
 M=np.column_stack(cols);sv0=np.linalg.svd(M[:72],compute_uv=False);assert np.array_equal(sv0,np.asarray(phase1['standardized_secant_singular_values']))
 sv=np.linalg.svd(M,compute_uv=False);rank=int(np.linalg.matrix_rank(M));cond=float(sv[0]/sv[-1])if sv[-1]>0 else None
 gate['same_frozen_rank_floor']=bool(rank==4 and sv[-1]>=.5 and cond is not None and cond<=50)
 out.update(new_feature_scale=scale,new_standardized_secant_row=M[-1].tolist(),new_rank=rank,new_singular_values=sv.tolist(),new_condition=cond)
else:
 gate['same_frozen_rank_floor']=False
 out.update(new_rank=None,new_singular_values=None,new_condition=None,rank_abstained='At least one source row failed visibility/coverage. No fabricated feature or selective dropping.')
out.update(gates=gate,qualified=all(gate.values()),no_fit_or_held=True,wall_s=time.monotonic()-tic)
write(D/'mouth-curve-qualification.json',out)
# Actual source-only close-up owner mask reader, never synthetic or held.
palette=np.array([[230,230,230],[75,75,75],[220,95,92],[220,151,180],[244,220,186],[150,69,80],[238,242,247],[72,136,197],[111,90,150],[186,121,74],[238,242,247],[72,136,197],[111,90,150],[186,121,74],[178,184,193]],np.uint8)
W=360;board=Image.new('RGB',(W*len(images),W+70),(248,249,251));d=ImageDraw.Draw(board)
try:font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',15)
except:font=ImageFont.load_default()
for i,(label,z,v)in enumerate(images):
 x0=i*W;board.paste(Image.fromarray(palette[z+1]).resize((W,W)),(x0,45));title=f'{label} | actual source'
 d.text((x0+7,8),title,font=font,fill=(0,0,0))
 for j,c in enumerate(centres):
  px=x0+c*W/SIZE;d.line((px,45,px,45+W),fill=(25,90,150),width=1)
  if v[j] is not None:
   py=45+v[j]*W/SIZE;d.ellipse((px-4,py-4,px+4,py+4),outline=(10,65,160),width=2)
 d.text((x0+7,W+48),f'actual median y={v}',font=font,fill=(0,0,0))
board.save(D/'actual-mouth-curve-source-board.jpg',quality=90)
print(json.dumps(out,indent=2,allow_nan=False),flush=True)
