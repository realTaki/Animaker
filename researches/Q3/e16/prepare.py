"""Actual native train observations only; no held rendering in this stage."""
from pathlib import Path
import sys,json,hashlib,os
import numpy as np
from PIL import Image,ImageDraw,ImageFont
H=Path(__file__).resolve().parent;E=Path(os.environ['ANIMAKE_E13_REPLAY']).resolve(strict=True);src=(E/'audit.py').read_text();ns={'__file__':str(E/'audit.py')};exec(compile(src.split('# Actual source-visible charts')[0],str(E/'audit.py'),'exec'),ns)
from render_views import Camera,raster,clay
AP,AT,al=ns['AP'],ns['AT'],ns['al'];assert ns['rawsha']=='6dc8bfd74835e482f625a6a27843d2780a898153fef5a0a51de060bfe476e926' and len(AT)==9647
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();audit=json.loads((E/'result.json').read_text());cand=list(range(8,15));assert all(audit['akane']['physical_mass_records'][g-1]['triangles']==133 and audit['akane']['physical_mass_records'][g-1]['physical_boundary_edges']==7 for g in cand)
target=(AP.min(0)+AP.max(0))/2;span=float(np.ptp(AP,axis=0).max())*1.25;height=float(np.ptp(AP[:,1]));train=[(0,0),(45,0),(90,0),(-45,0),(-90,0),(180,0)];held=[(30,0),(-30,0),(75,0),(-75,0),(120,0),(-120,0),(150,0),(-150,0),(0,18),(90,18),(180,-15)];orig=al[2]+1

def native(y,p,S):
 cam=Camera(target,span,y,p,(S,S));hit,bar,d=raster(cam(AP),AT,cam.size,one_sided=False);m=hit>=0;ids=np.zeros((S,S),np.uint8);ids[m]=orig[hit[m]];return cam,m,ids,d,hit
vis=[];for_board=[]
for y,p in train:
 cam,mask,l,d,hit=native(y,p,512);vis.append(np.bincount(l.ravel(),minlength=21));for_board.append((cam,mask,l,hit))
vis=np.array(vis);chosen=[g for g in cand if int((vis[:,g]>=200).sum())>=2];assert len(chosen)>=2;K=len(chosen);RL=np.full(21,K+1,np.uint8);RL[0]=0
for i,g in enumerate(chosen,1):RL[g]=i
ids=[];mask=[];depth=[];cams=[];vis128=[]
for y,p in train:
 c,m,l,d,hit=native(y,p,128);label=RL[l];dep=np.where((label>=1)&(label<=K),d,np.nan);assert np.array_equal(label>0,m);ids.append(label);mask.append(m);depth.append(dep);cams.append(c.describe());vis128.append(np.bincount(label.ravel(),minlength=K+2))
ids=np.asarray(ids);mask=np.asarray(mask);depth=np.asarray(depth);O=H/'train';O.mkdir(mode=0o700);np.savez_compressed(O/'A-mask-ids.npz',mask=mask,labels=ids);np.savez_compressed(O/'B-visible-depth.npz',mask=mask,labels=ids,depth_camera_m=depth)
# All target eligibility decided solely on native training rasters; source truth and fresh held maps are NOT exported/prepared here.
rec={'schema':'Q3-e16-train-observation-source-v1','akane_fbx_sha256':ns['rawsha'],'e13_audit_sha256':sha(E/'result.json'),'native_source_hair_triangles':len(AT),'candidate_original_source_global_ids':cand,'candidate_original_triangle_count_each':133,'candidate_original_boundary_edges_each':7,'selected_original_source_ids':chosen,'excluded':[g for g in cand if g not in chosen],'K':K,'train_source_visibility_512':{str(g):vis[:,g].tolist()for g in cand},'train_source_visibility_128':np.array(vis128).tolist(),'target_m':target.tolist(),'span_m':span,'H_m':height,'train_views':cams,'held_cameras_spec_only':held,'fit_grid_size':128,'A_mask_ids_sha256':sha(O/'A-mask-ids.npz'),'B_observed_depth_sha256':sha(O/'B-visible-depth.npz'),'B_depth_finite_target_pixels_count':int(np.isfinite(depth).sum()),'B_no_hidden_or_neutral_depth':bool(np.array_equal(np.isfinite(depth),(ids>=1)&(ids<=K)))};assert rec['B_no_hidden_or_neutral_depth'];(O/'camera.json').write_text(json.dumps(rec,indent=2,sort_keys=True,allow_nan=False)+'\n')
# Actual native training view board: label and depth of observed foreground targets only, no original raw meshes.
colors=np.array([[255,255,255],[197,55,99],[0,161,179],[240,160,40],[102,122,222],[0,166,106],[170,81,225],[190,100,50],[138,144,157]],np.uint8);S=260;gap=12;W=3*(S+gap)+gap;Y=4*(S+gap)+95;board=Image.new('RGB',(W,Y),'#f5f3ee');D=ImageDraw.Draw(board);font='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';F=ImageFont.truetype(font,21);sm=ImageFont.truetype(font,14);D.text((gap,8),'Q3/e16 — Actual visible native labels vs visible camera depth',font=F,fill='#293a49');D.text((gap,39),'Full hair camera and occlusion; only fixed eligible open accents receive target IDs.',font=sm,fill='#293a49')
for i,(cam,m,l,hit)in enumerate(for_board):
 y,x=divmod(i,3);z=RL[l];col=np.full(z.shape+(3,),255,np.uint8);valid=(z>=1)&(z<=K);col[valid]=colors[z[valid]];col[z==K+1]=[138,144,157];x0=gap+x*(S+gap);y0=65+y*(S+gap);board.paste(Image.fromarray(col).resize((S,S),Image.Resampling.NEAREST),(x0,y0));D.text((x0+3,y0+2),f'{train[i][0]:g}°',font=sm,fill='#293a49')
 dep=depth[i];f=np.isfinite(dep);z=ids[i];im=np.full((128,128,3),255,np.uint8);im[z==K+1]=[180,180,180];vals=np.clip((dep[f]+span/2)/span,0,1);im[f]=np.stack([30+vals*210,55+vals*120,235-vals*210],-1).astype(np.uint8);y0=65+(y+2)*(S+gap);board.paste(Image.fromarray(im).resize((S,S),Image.Resampling.NEAREST),(x0,y0));D.text((x0+3,y0+2),f'{train[i][0]:g}° depth',font=sm,fill='#293a49')
board.save(O/'actual-observations.jpg',quality=94,optimize=True);print('source train allowed IDs',chosen,'excluded',rec['excluded'],'512 visible',rec['train_source_visibility_512'],'128 visible',rec['train_source_visibility_128'],'native target-depth pixels',rec['B_depth_finite_target_pixels_count'],'camera SHA',sha(O/'camera.json'))
