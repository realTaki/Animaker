from pathlib import Path
import sys,json,hashlib,argparse,ast,collections,os
import numpy as np
from PIL import Image,ImageDraw,ImageFont
H=Path(__file__).resolve().parent;E=Path(os.environ['ANIMAKE_E16_REPLAY']).resolve(strict=True);E13=Path(os.environ['ANIMAKE_E13_REPLAY']).resolve(strict=True);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();cfg=json.loads((E/'train/camera.json').read_text());K=cfg['K'];span=cfg['span_m'];S=512;N=128

def frozen_func(path,name):
 node=next(x for x in ast.parse(path.read_text()).body if isinstance(x,ast.FunctionDef)and x.name==name);ns={'np':np,'collections':collections};exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),ns);return ns[name]

def parse(path):
 with Image.open(path)as img:
  sz=img.size;assert abs(sz[0]/sz[1]/1.5-1)<=.03,'aspect outside frozen tolerance';im=np.array(img.convert('RGB').resize((1536,1024),Image.Resampling.LANCZOS)if sz!=(1536,1024)else img.convert('RGB'))
 fg=[];valid=[];depth=[];pix128=[]
 for i in range(6):
  y,x=divmod(i,3);a=im[y*S:(y+1)*S,x*S:(x+1)*S].astype(float);g=a.mean(2);m=g<248;m[:32]=False;v=m&((a.max(2)-a.min(2))<=16)&(g>=12)&(g<=244);d=np.where(v,(np.clip(g,16,240)-128)/224*span,np.nan)
  ss=np.stack([d[j::4,k::4]for j,k in ((1,1),(1,2),(2,1),(2,2))]);p=np.where(np.isfinite(ss).all(0),np.mean(ss,axis=0),np.nan);fg.append(m);valid.append(v);depth.append(d);pix128.append(p)
 return np.array(fg),np.array(valid),np.array(pix128),sz,im

def err(x,y,m):
 d=(x[m]-y[m])*1000
 if not len(d):return {'n':0,'mae_mm':None,'rmse_mm':None,'p90_abs_mm':None,'mean_signed_bias_mm':None}
 return {'n':len(d),'mae_mm':float(np.abs(d).mean()),'rmse_mm':float(np.sqrt(np.mean(d*d))),'p90_abs_mm':float(np.percentile(np.abs(d),90)),'mean_signed_bias_mm':float(d.mean())}

def qualify(path,out):
 assert not out.exists();out.mkdir(mode=0o700);fg,valid,C,sz,raw=parse(path);b=np.load(E/'train/B-visible-depth.npz',allow_pickle=False);a=np.load(E/'train/A-mask-ids.npz',allow_pickle=False);assert sha(E/'train/B-visible-depth.npz')==cfg['B_observed_depth_sha256']and sha(E/'train/A-mask-ids.npz')==cfg['A_mask_ids_sha256'];assert np.array_equal(a['mask'],b['mask']) and np.array_equal(a['labels'],b['labels']);lab=b['labels'];target=np.isfinite(b['depth_camera_m']);real=b['depth_camera_m'];eligible=np.isfinite(C)&target;estimate=np.where(target,C,np.nan);np.savez_compressed(out/'C-depth-packet.npz',mask=a['mask'],labels=lab,depth_camera_m=estimate)
 # Qualification/evaluation only actual full native source train depth. Never used to calibrate parsed C.
 src=(E13/'audit.py').read_text();ns={'__file__':str(E13/'audit.py')};exec(compile(src.split('# Actual source-visible charts')[0],str(E13/'audit.py'),'exec'),ns);assert ns['rawsha']==cfg['akane_fbx_sha256'];P,T,al=ns['AP'],ns['AT'],ns['al'];from render_views import Camera,raster
 native512=[];native128=[];nativeMasks=[]
 for i,c in enumerate(cfg['train_views']):
  for s in (512,128):
   cam=Camera(cfg['target_m'],span,c['yaw_deg'],c['pitch_deg'],(s,s));hit,_,dep=raster(cam(P),T,cam.size,one_sided=False);m=hit>=0
   if s==512:native512.append(m)
   else:
    assert np.array_equal(m,a['mask'][i]);assert np.array_equal(dep[target[i]],real[i][target[i]]);nativeMasks.append(m);native128.append(np.where(m,dep,np.nan))
 native512=np.asarray(native512);native128=np.asarray(native128);nativeMasks=np.asarray(nativeMasks);rows=[]
 for i in range(6):
  m=native512[i];g=fg[i];v=valid[i];n=nativeMasks[i];c=np.isfinite(C[i]);t=target[i];p=eligible[i];rows.append({'view':i+1,'native_generated_silhouette_iou':float((m&g).sum()/(m|g).sum()),'grayscale_foreground_coverage':float(v.sum()/max(1,g.sum())),'all_native_visible_depth_coverage':float((n&c).sum()/n.sum()),'native_target_visible_pixels':int(t.sum()),'valid_target_depth_pixels':int(p.sum()),'target_error':err(C[i],real[i],p),'full_visible_error':err(C[i],native128[i],n&c)})
 per=[]
 for i,g in enumerate(cfg['selected_original_source_ids'],1):
  m=lab==i;v=m&eligible;per.append({'id':i,'native_source_mass':g,'actual_target_pixels':int(m.sum()),'valid_depth_pixels':int(v.sum()),'coverage':float(v.sum()/m.sum()),**err(C,real,v)})
 target_err=err(C,real,eligible);full_err=err(C,native128,np.isfinite(C)&nativeMasks);coverage=float(eligible.sum()/target.sum())
 # Candidate C point count uses exactly same native camera and valid observed target depths; missing points never completed.
 pts=[];labs=[]
 for i,c in enumerate(cfg['train_views']):
  m=eligible[i];y,x=np.nonzero(m);sc=N/c['picture_height_m'];q=np.c_[((x+.5)-N/2)/sc,(N/2-(y+.5))/sc,C[i][m]];pts.append(np.asarray(c['target_m'])+q@np.asarray(c['axes_right_up_back']));labs.append(lab[i][m])
 P=np.vstack(pts)if any(len(x)for x in pts)else np.empty((0,3));L=np.concatenate(labs)if any(len(x)for x in labs)else np.empty(0,np.uint8);k=np.c_[np.rint(P*1e7).astype(np.int64),L];_,ix=np.unique(k,axis=0,return_index=True);ix.sort();P=P[ix];L=L[ix];np.savez_compressed(out/'C-support-points.npz',points=P,labels=L)
 prior=json.loads((E/'fit/fit-receipt.json').read_text());forcap=[{'id':i,'native_mass':q['native_source_mass'],'prior_matched_sample_count':q['same_max_samples'],'C_distinct_estimated_points':int(np.sum(L==i))}for i,q in enumerate(prior['targets'],1)]
 gate={'all_native_silhouette_iou_ge85_mean_ge90':all(r['native_generated_silhouette_iou']>=.85 for r in rows)and np.mean([r['native_generated_silhouette_iou']for r in rows])>=.90,'grayscale_foreground_coverage_every_ge95':all(r['grayscale_foreground_coverage']>=.95 for r in rows),'all_native_visible_depth_coverage_each_view_ge90':all(r['all_native_visible_depth_coverage']>=.90 for r in rows),'target_depth_coverage_pooled_each_lock_ge90':coverage>=.9 and all(q['coverage']>=.9 for q in per),'target_depth_MAE_le15mm':target_err['mae_mm']is not None and target_err['mae_mm']<=15,'target_depth_p90_abs_le35mm':target_err['p90_abs_mm']is not None and target_err['p90_abs_mm']<=35,'target_depth_abs_bias_le10mm':target_err['mean_signed_bias_mm']is not None and abs(target_err['mean_signed_bias_mm'])<=10,'each_lock_target_MAE_le25mm':all(q['mae_mm']is not None and q['mae_mm']<=25 for q in per),'each_target_estimated_unique_point_count_ge_frozen_cap':all(q['C_distinct_estimated_points']>=q['prior_matched_sample_count']for q in forcap)};res={'schema':'Q3-e16-C-generated-visible-depth-qualification','source_input_sha256':sha(H/'native-train-sheet.png'),'generated_image_sha256':sha(path),'image_size':list(sz),'native_camera_sha256':sha(E/'train/camera.json'),'prior_source_B_depth_sha256':cfg['B_observed_depth_sha256'],'fixed_camera_span_m':span,'fixed_gray_mapping':'16=-span/2,128=0,240=+span/2 toward camera; white external','per_view':rows,'mean_silhouette_iou':float(np.mean([q['native_generated_silhouette_iou']for q in rows])),'actual_pooled_target_depth_coverage':coverage,'native_target_depth_errors':target_err,'all_actual_visible_depth_errors':full_err,'per_target':per,'estimated_support':forcap,'C_packet_sha256':sha(out/'C-depth-packet.npz'),'C_support_sha256':sha(out/'C-support-points.npz'),'gates':gate,'admitted':all(gate.values())};(out/'qualification.json').write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n');print(json.dumps({'sha':sha(out/'qualification.json'),'admitted':res['admitted'],'silhouette_iou':res['mean_silhouette_iou'],'target_coverage':coverage,'target_errors':target_err,'all_actual_visible_depth_errors':full_err,'per_target':per,'gates':gate},indent=2))
 # Actual fixed image and true metric depth/error board; no depth/raster sent to generator.
 P=240;g=10;W=4*(P+g)+g;Y=65+6*(P+25)+20;board=Image.new('RGB',(W,Y),'#f5f3ee');D=ImageDraw.Draw(board);font='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';F=ImageFont.truetype(font,23);sm=ImageFont.truetype(font,15);D.text((12,8),'Q3/e16-C — Actual in-app estimated depth vs real visible metric depth',font=F,fill='#263d52');titles=['Actual native input','Actual ImageGen gray map','Actual native visible depth (truth)','Absolute error: 0→60mm red']
 for j,t in enumerate(titles):D.text((g+j*(P+g),38),t,font=sm,fill='#263d52')
 srcim=np.array(Image.open(H/'native-train-sheet.png').convert('RGB'))
 for i in range(6):
  y,x=divmod(i,3);y0=65+i*(P+25);D.text((g,y0),f'{cfg["train_views"][i]["yaw_deg"]:g}°',font=sm,fill='#263d52');native=native128[i];valid_n=np.isfinite(native);nimg=np.full((N,N,3),255,np.uint8);v=np.clip(128+native[valid_n]/span*224,16,240).astype(np.uint8);nimg[valid_n]=np.repeat(v[:,None],3,axis=1);eimg=np.full((N,N,3),255,np.uint8);ok=valid_n&np.isfinite(C[i]);eimg[valid_n]=[65,65,75];q=np.clip(np.abs(C[i][ok]-native[ok])*1000/60,0,1);eimg[ok]=np.stack([55+200*q,170*(1-q),110*(1-q)],-1).astype(np.uint8)
  for j,im in enumerate((srcim[y*S:(y+1)*S,x*S:(x+1)*S],raw[y*S:(y+1)*S,x*S:(x+1)*S],nimg,eimg)):board.paste(Image.fromarray(im).resize((P,P),Image.Resampling.NEAREST if j>=2 else Image.Resampling.LANCZOS),(g+j*(P+g),y0+18))
 board.save(out/'actual-depth-comparison.jpg',quality=94,optimize=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--image',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();qualify(a.image,a.out)
