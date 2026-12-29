"""Frozen measurement/evaluation of one native rear vent role correction."""
from pathlib import Path
import sys,json,time,collections
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from common import *
repo,wd,src=map(Path,sys.argv[1:]);sys.path.insert(0,str(repo/'base/qa'))
from posed_glb import PosedGLB,join
from render_views import Camera,raster,clay,visible_edges
from preflight import check
T0=time.monotonic()
for a,b in (x.split('  ',1)for x in (wd/'prereg.sha256').read_text().splitlines()):assert sha(wd/b)==a
for a,b in (x.split('  ',1)for x in (wd/'freeze.sha256').read_text().splitlines()):assert sha(wd/b)==a
B0=json.loads((wd/'build.json').read_text());obs=json.loads((wd/'observation.json').read_text());old=PosedGLB(src);new=PosedGLB(wd/'candidate.glb')
assert sha(src)==SOURCE_SHA==B0['sourceSHA'] and sha(wd/'candidate.glb')==B0['candidateSHA']
assert sha(repo/obs['source_path'])==obs['source_sha256']
assert old.file.bin==new.file.bin[:len(old.file.bin)]
for k in ('nodes','skins','animations','materials','images','textures','samplers','scenes'):
 assert old.doc.get(k)==new.doc.get(k),k
assert old.doc['accessors']==new.doc['accessors'][:len(old.doc['accessors'])]
assert old.doc['bufferViews']==new.doc['bufferViews'][:len(old.doc['bufferViews'])]
A=native_surfaces(old);B=native_surfaces(new);assert set(A)==set(B)
S=set(SELECTED);unchanged=set(A)-S
assert all(A[n][2]==B[n][2]for n in unchanged)
for n in S:
 p=A[n][2];q=B[n][2];a=arrays(old,p);b=arrays(new,q)
 assert all(np.array_equal(a[k],b[k])for k in a if k not in ('POSITION','NORMAL'))
 assert np.array_equal(old.triangles(n,p),new.triangles(n,q))
 assert all(p[k]==q[k]for k in p if k!='attributes')
 assert all(np.isfinite(b[k]).all()for k in ('POSITION','NORMAL'))
 assert np.max(np.abs(np.linalg.norm(b['NORMAL'],axis=1)-1))<2e-6
parts0={p.name:p for p in old.parts()};parts1={p.name:p for p in new.parts()}
T=count=lambda p:sum(len(x.triangles)for x in p.values())
assert T(parts0)==T(parts1)==59520
for n in unchanged:assert np.array_equal(parts0[n].points,parts1[n].points)
readback={'active_triangles':T(parts1),'unchanged_native_primitives':len(unchanged),'native_exact_original_BIN_prefix':True,
 'unchanged_native_nodes_skins_material_textures_animation_scene_accessors':True,'selected_index_UV_J_W_exact':True}
def pose(model,clip,t):
 return {p.name:p for p in (model.parts()if clip=='rest'else model.parts(clip=clip,time=t))}
def gap(parts,coat,hem):
 p=parts[coat].points[:408].reshape(24,17,3)[:,-1];h=parts[hem].points[:96].reshape(16,6,3).mean(1)
 a,b=p[:-1],p[1:];v=b-a
 t=np.clip(np.einsum('nmi,mi->nm',h[:,None]-a[None],v)/np.einsum('mi,mi->m',v,v)[None],0,1)
 near=a[None]+t[...,None]*v[None]
 return np.linalg.norm(h[:,None]-near,axis=2).min(1)
base=json.loads((wd/'baseline-physical.json').read_text());assert base['source_sha256']==SOURCE_SHA
pose_rows=[];physical_ok=True;nonhem_ok=True;gap_ok=True
for (clip,t),prior in zip(POSES,base['poses']):
 p0=pose(old,clip,t);p1=pose(new,clip,t)
 assert all(np.array_equal(p0[n].points,p1[n].points)for n in unchanged)
 q=check(new,(clip,t));assert q['pose']==prior['pose'] and q['time']==prior['time']
 good=all(all(z[k]==0 for k in ('zero','open','over','wrong','fold170','strict_self'))for z in q['parts'].values())
 physical_ok &= good
 novel=sorted(set(q['cross_pairs'])-set(prior['cross_pairs']))
 inc={k:[prior['cross_pairs'].get(k,0),v]for k,v in q['cross_pairs'].items()if tuple(k.split(' | '))not in OWN_HEM and v>prior['cross_pairs'].get(k,0)}
 nonhem_ok &= not novel and not inc
 gaps=[]
 for c,h in zip(COAT,HEM):
  a,b=gap(p0,c,h),gap(p1,c,h);worse=float((b-a).max());gap_ok &= worse<=.001
  gaps.append({'pair':[c,h],'old_mean_mm':float(a.mean()*1000),'new_mean_mm':float(b.mean()*1000),'old_max_mm':float(a.max()*1000),
   'new_max_mm':float(b.max()*1000),'max_per_ring_regression_mm':worse*1000})
 row={'pose':clip,'time':t,'prior':prior,'candidate':q,'novel_named_pairs':novel,'increased_non_own_hem_pairs':inc,'owner_hem_centerline_edge_gaps':gaps,'all_unrelated_native_pose_positions_exact':True}
 pose_rows.append(row);print(clip,'cross',prior['cross_total'],q['cross_total'],'novel',novel,'increased',inc,'gap mm',[(x['old_max_mm'],x['new_max_mm'])for x in gaps],flush=True)
# Actual source image planes: same approximate registration as prior role, no
# changes to cameras and no evaluation-to-fit feedback.
image=Image.open(repo/obs['source_path']).convert('RGB')
def render(parts,cam):
 pp=list(parts.values());P,F,owner=join(pp);v=cam(P)
 hit,bar,near=raster(v,F,cam.size,one_sided=np.array([not p.two_sided for p in pp])[owner])
 own=np.where(hit>=0,owner[np.maximum(hit,0)],-1);m=hit>=0
 leg=np.isin(own,[i for i,p in enumerate(pp)if p.name in ('leg R/0','leg L/0')])
 coat=np.isin(own,[i for i,p in enumerate(pp)if p.name.startswith(('long coat tail','coat visible hem'))])
 im=clay(P,F,hit,cam)
 tint=im.copy();tint[leg]=np.clip(tint[leg]*[.9,.65,.38],0,255).astype(np.uint8);tint[coat]=np.clip(tint[coat]*[.57,.79,.97],0,255).astype(np.uint8)
 return dict(leg=leg,coat=coat,mask=m,clay=Image.fromarray(im),tint=Image.fromarray(tint))
def iou(a,b):u=(a|b).sum();return float((a&b).sum()/u)if u else None
rows=[];renders=[];preserve=True
for j,rect in enumerate(obs['raster_rects']):
 cam,ppm=camera(obs,j,rect,Camera);a,b=render(parts0,cam),render(parts1,cam);renders.append([a,b])
 A,B=int(a['leg'].sum()),int(b['leg'].sum())
 row={'view':j,'yaw':obs['camera_yaws'][j],'old_visible_leg_px':A,'new_visible_leg_px':B,
      'whole_crop_IoU':iou(a['mask'],b['mask']),'visible_leg_IoU':iou(a['leg'],b['leg']),
      'leg_area_rel_change':float(abs(A-B)/max(A,1))}
 if j<3:preserve &= row['whole_crop_IoU']>=.97 and row['visible_leg_IoU']>=.97 and row['leg_area_rel_change']<=.05
 rows.append(row)
cam,ppm=camera(obs,3,obs['rear_fit_rect'],Camera);rect=obs['rear_fit_rect']
target=np.array(obs['rear_visible_inner_rail_rows'],float);ys=target[:,0];train=[]
for name,col in zip(COAT,[2,1]):
 x0,_=rail_projection(parts0[name].points,cam,rect,ys);x1,_=rail_projection(parts1[name].points,cam,rect,ys)
 want=target[:,col]
 train.append({'part':name,'prior_x':x0.tolist(),'candidate_x':x1.tolist(),'target_x':want.tolist(),'old_errors_px':abs(x0-want).tolist(),'new_errors_px':abs(x1-want).tolist()})
mean_old=float(np.mean([x for v in train for x in v['old_errors_px']]));mean_new=float(np.mean([x for v in train for x in v['new_errors_px']]))
maeimprove=1-mean_new/mean_old
skin=[];rect=obs['raster_rects'][3];a,b=renders[3]
sides={'screen_left':[0,0],'screen_right':[0,0]};center=obs['camera_anchors'][3][0]*1536/1350
for y,x0,x1 in obs['rear_visible_skin_check_intervals']:
 lo,hi=x0-rect[0],x1-rect[0];row=y-rect[1];before=int(a['leg'][row,lo:hi].sum());after=int(b['leg'][row,lo:hi].sum())
 side='screen_left'if (x0+x1)/2<center else 'screen_right';sides[side][0]+=before;sides[side][1]+=after
 skin.append(dict(y=y,x0=x0,x1=x1,before_visible_leg_px=before,after_visible_leg_px=after,reference_visible_skin_span_px=hi-lo))
skin_gain=sum(v[1]-v[0]for v in sides.values())
gates={'identity_and_exact_unchanged_native':True,'selected_native_self_topology_all_sampled_states':bool(physical_ok),
       'no_novel_or_increased_non_own_hem_contacts':bool(nonhem_ok),'own_hem_edge_distance_regression_le1mm':bool(gap_ok),
       'rear_training_inner_edge_error_reduces_ge30pct':bool(maeimprove>=.30),'rear_observed_skin_support_gain_ge20_each_side_nonregression':bool(skin_gain>=20 and all(v[1]>=v[0]for v in sides.values())),
       'front_oblique_profile_prior_visible_shape_nonregression':bool(preserve)}
# Actual clay/ID board with exact source crops, final before/after (not standard
# material screenshots yet). Source colors shown in actual original design.
CW=280;H=330;gap=10;W=CW*4+2*gap;out=Image.new('RGB',(W,65+3*H+62),'#f4f1ed');d=ImageDraw.Draw(out)
font='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';title=ImageFont.truetype(font,23);txt=ImageFont.truetype(font,15)
d.text((8,7),'Willow | actual local rear coat vent, fixed role geometry and native rig',font=title,fill='#203847')
d.text((8,38),'Source design / previous native clay / candidate native clay. Amber = leg, blue = coat. Same historical camera gauge.',font=txt,fill='#304d63')
for j,rect in enumerate(obs['raster_rects']):
 x=j*CW+gap
 for i,im in enumerate([image.crop(rect),renders[j][0]['tint'],renders[j][1]['tint']]):
  y=65+i*H;label=('Source', 'Previous', 'Candidate')[i]+f" {obs['camera_yaws'][j]}°"
  if i>0:label+=f" | leg px {rows[j][('old'if i==1 else'new')+'_visible_leg_px']}"
  d.text((x,y),label,font=txt,fill='#243b4d')
  im=im.copy();im.thumbnail((CW-12,H-25));out.paste(im,(x+(CW-im.width)//2,y+21))
y=65+3*H
d.text((8,y+6),f'Source rear edge MAE {mean_old:.2f} → {mean_new:.2f}px; observed rear leg support gain {skin_gain:+d}px; fixed 59,520T.',font=txt,fill='#243b4d')
d.text((8,y+28),f'Local numeric gates {sum(gates.values())}/{len(gates)}. Dark central garment context and overall shape remain separate visual questions.',font=txt,fill='#243b4d')
out.save(wd/'actual-rear-vent-clay.jpg',quality=94,subsampling=0,optimize=True)
result={'source_sha256':sha(src),'candidate_sha256':sha(wd/'candidate.glb'),'readback':readback,'pose_reports':pose_rows,'rest_projection':rows,
 'rear_training_rail_rows':train,'rear_training_mae_px':[mean_old,mean_new],'rear_training_relative_improvement':maeimprove,
 'rear_observed_skin_intervals':skin,'rear_observed_skin_support_by_screen_side':sides,'rear_observed_skin_support_gain_px':skin_gain,
 'gates':gates,'numeric_count':sum(gates.values()),'overall_numeric':all(gates.values()),'board_sha256':sha(wd/'actual-rear-vent-clay.jpg'),
 'scope':'One candidate measured rear source only; reference gauge and historical exposure approximate. Pose samples exclude continuous dynamics. Inherited physical contacts remain as reported, not source hidden geometry truth.',
 'elapsed_s':time.monotonic()-T0}
(wd/'result.json').write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')
print('SCORING',json.dumps({'gates':gates,'rear_mae':result['rear_training_mae_px'],'rear_skin':sides,'rows':rows},indent=2),flush=True)
