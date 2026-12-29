"""Source-only exact known-vertex 2D visibility proof; no weight estimation or held target."""
from pathlib import Path
import sys,json,hashlib,time
import numpy as np
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parent;C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(C/'base/qa'))
from posed_glb import PosedGLB,join
from render_views import Camera,raster,clay
from crossing_witness_visibility import OpaqueOrthographicView
S=C/'dist/willow/willow-wardrobe.glb';m=PosedGLB(S);assert all(x.get('alphaMode','OPAQUE')=='OPAQUE'for x in m.doc['materials'])
G=np.load(D/'private-sleeve-source-geom.npz');P=G['P'];roi=G['roi'];ix=G['ix'];inv=G['inv'];cn='Cloth turn and rest';L=m.clip_length(cn)
pairs=[(.4,-105),(.4,-90),(.4,-75),(.34,-105),(.46,-75)]
obs=[];masks=[];diagnostic=[];images=[];st=time.monotonic();parts_cache={}
for f,y in pairs:
 if f not in parts_cache:parts_cache[f]=m.parts(clip=cn,time=L*f)
 parts=parts_cache[f];ownerid=next(k for k,p in enumerate(parts)if p.name=='Bishop sleeve r/0');sl=parts[ownerid];Q=sl.points[ix];dup=float(np.max(np.linalg.norm(sl.points-Q[inv],axis=1))*1000)
 vv,ff,owner=join(parts);one=np.concatenate([np.full(len(p.triangles),not p.two_sided,bool)for p in parts])
 cam=Camera((Q.min(0)+Q.max(0))/2,.60,y,pitch=0,size=(640,640));view=OpaqueOrthographicView(vv,ff,owner,cam,one)
 xy=cam(Q[roi]);good=np.zeros(len(roi),bool);reasons={}
 for i,z in enumerate(xy):
  if np.any(z[:2]<0)or np.any(z[:2]>=640):why='outside'
  else:
   bi=tuple(np.floor(z[:2]/view.tile).astype(int));ids=view.bins.get(bi,np.empty(0,int))
   if len(ids):
    w=view.bary(ids,z);inside=np.all(w>=-1e-9,axis=1)&np.all(w<=1+1e-9,axis=1);ids=ids[inside];w=w[inside]
   if not len(ids):why='no_frontface_at_ray'
   else:
    d=(w*view.tr[ids,:,2]).sum(1);top=float(d.max());tied=(top-d)<=1e-7
    qualifies=(abs(d-z[2])<=1e-7)&tied&(owner[ids]==ownerid)
    if top-z[2]>1e-7:why='occluded'
    elif not qualifies.any()or not np.all(owner[ids[tied]]==ownerid):why='unknown_owner_or_depth'
    else:why='actual_visible';good[i]=True
  reasons[why]=reasons.get(why,0)+1
 # actual raster for readers; only exact-ray qualified marker roster later converted to quantized observations.
 hit,_,dep=raster(cam(vv),ff,cam.size,one);img=Image.fromarray(clay(vv,ff,hit,cam)).convert('RGB')
 images.append(img);obs.append(xy[:,:2]);masks.append(good)
 diagnostic.append({'phase':f,'yaw_deg':y,'same_original_native_camera':cam.describe(),'tested_actual_source_marker_count':len(roi),'actual_visibility':reasons,'actual_source_physical_duplicate_pose_mm_max':dup,'actual_scene_context_part_count':len(parts),'actual_scene_triangles':len(ff)})
 print(f,y,dup,reasons,flush=True)
masks=np.asarray(masks);obs=np.asarray(obs);common=masks.all(0);idx=np.flatnonzero(common);r=roi[idx]
sa=G['actual_A_singular'][r];sb=G['actual_B_singular'][r];rankA=np.sum(sa>1e-7,axis=1);rankB=np.sum(sb>1e-7,axis=1)
print('common visible',len(r),'A ranks',np.bincount(rankA,minlength=5),'B ranks',np.bincount(rankB,minlength=5),flush=True)
# Deterministic all common source material markers, no selection by target W or observed residual.
# Actual measured projected coords at true source visible known IDs stored private; pixel-nearest
# center quantization will be a fixed measurement stage if parent approves, not noise invented.
np.savez_compressed(D/'private-sleeve-visible-marker-observations.npz',physical_indices=r,all_projected_px=obs[:,idx],observation_unique_view_pairs=np.asarray(pairs),common_visibility=common)
out={'scope':'exact original native source-known visible 2D homologous point IDs (oracle controlled measurements), not feature detector/tracking. All 215 source materials opaque; actual full scene triangles source visibility including other layers, original one/two-sided policy. No source author W in marker selection. No held angles/frames tested.','source_scout_5_unique_combinations':diagnostic,'all5_common_visible_marker_count':len(r),'common_visible_actual_A_rank_hist':np.bincount(rankA,minlength=5).tolist(),'common_visible_actual_B_rank_hist':np.bincount(rankB,minlength=5).tolist(),'B_min_sigma_common_visible_quantiles':np.quantile(sb[:,-1],[0,.1,.5,.9,1]).tolist() if len(r)else [],'B_condition_common_visible_quantiles':np.quantile(sb[:,0]/sb[:,-1],[0,.1,.5,.9,1]).tolist()if len(r)else [],'elapsed_s':time.monotonic()-st}
(D/'sleeve-source-visibility-scout.json').write_text(json.dumps(out,indent=2)+'\n')
# Actual source native render board annotated all common visible points.
font=lambda n:ImageFont.load_default(size=n)
board=Image.new('RGB',(1600,760),'#edf1f6');d=ImageDraw.Draw(board);d.text((10,10),'Actual Willow sleeve | source-known common material points in 5 view/pose combinations',font=font(21),fill='#1c334a')
d.text((10,40),'Visible marker oracle (not automatic tracking); original complete source scene depth and opaque owner checked.',font=font(15),fill='#1c334a')
for k,(im,xy,(f,y))in enumerate(zip(images,obs,pairs)):
 d.text((k*320+8,73),f'phase {f:.2f}, yaw {y:+d} deg',font=font(16),fill='#213249')
 d.text((k*320+8,94),f'visible {int(masks[k].sum())}; common {len(r)}',font=font(15),fill='#213249')
 im=im.resize((320,320));g=ImageDraw.Draw(im);coords=xy[idx]*.5
 for x,y0 in coords:g.ellipse((x-1.25,y0-1.25,x+1.25,y0+1.25),fill='#db3d44')
 board.paste(im,(k*320,118))
 # unobstructed point-only crop actual camera source positions; show geometric sampling.
 dark=Image.new('RGB',(320,280),'#ffffff');a=ImageDraw.Draw(dark)
 for x,y0 in coords:a.ellipse((x-1.1,y0-20-1.1,x+1.1,y0-20+1.1),fill='#d33345')
 board.paste(dark,(k*320,453))
d.text((10,731),'Red = independently exact-ray visible original source material IDs common to all five combinations. No weight fit.',font=font(16),fill='#263749')
board.save(D/'source-visible-marker-board.jpg',quality=92,subsampling=0)
print('elapsed',out['elapsed_s'],'B condition',out['B_condition_common_visible_quantiles'])
