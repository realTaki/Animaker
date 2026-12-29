from pathlib import Path
import sys,json,hashlib,ast,collections,os
import numpy as np
from PIL import Image,ImageDraw,ImageFont
H=Path(__file__).resolve().parent;E=Path(os.environ['ANIMAKE_E16_REPLAY']).resolve(strict=True);C=Path(os.environ['ANIMAKE_C_REPLAY']).resolve(strict=True);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();cfg=json.loads((E/'train/camera.json').read_text());K=cfg['K'];N=128;span=cfg['span_m'];rec=json.loads((H/'prepared/receipt.json').read_text());a=np.load(H/'prepared/safe-visible-mask.npz',allow_pickle=False);assert sha(H/'prepared/safe-visible-mask.npz')==rec['safe_mask_sha256'];m=a['mask'];labels=a['labels'];safe=a['safe_target'];assert np.array_equal(safe,np.asarray(safe,bool));ir=json.loads((H/'inference/inference-receipt.json').read_text());assert ir['runtime_version']=='1.20.1'and ir['provider']==['CPUExecutionProvider']and ir['actual_inferences']==6;D=[]
for i,row in enumerate(ir['rows'],1):
 f=H/'inference'/f'depth-{i}.npz';assert sha(f)==row['output_sha256'];D.append(np.load(f,allow_pickle=False)['relative_depth'])
D=np.array(D);assert D.shape==(6,N,N)and np.isfinite(D).all();O=H/'qualification';assert not O.exists();O.mkdir(mode=0o700)

def project(P,c):
 q=(P-np.array(c['target_m']))@np.asarray(c['axes_right_up_back']).T;s=N/c['picture_height_m'];return np.c_[N/2+s*q[:,0],N/2-s*q[:,1],q[:,2]]
# Calibrate solely against mask-only metric silhouette proxy, before native truth is loaded.
g=(np.arange(N)+.5)/N-.5;P=np.stack(np.meshgrid(g,g,g,indexing='ij'),-1).reshape(-1,3)*span+np.asarray(cfg['target_m']);flat=np.arange(len(P))
for i,c in enumerate(cfg['train_views']):
 q=project(P,c);x=np.floor(q[:,0]).astype(int);y=np.floor(q[:,1]).astype(int);v=(x>=0)&(x<N)&(y>=0)&(y<N);keep=np.zeros(len(P),bool);keep[v]=m[i,y[v],x[v]];P=P[keep];flat=flat[keep]
assert len(P)>0;votes=np.zeros((len(P),K+2),np.int16);output=[];cal=[];proxy=[]
for i,c in enumerate(cfg['train_views']):
 q=project(P,c);x=np.floor(q[:,0]).astype(int);y=np.floor(q[:,1]).astype(int);pix=y*N+x;order=np.lexsort((flat,-q[:,2],pix));ix=order[np.r_[True,np.diff(pix[order])!=0]];p=np.full((N,N),np.nan);p[y[ix],x[ix]]=q[ix,2];proxy.append(p);qmask=m[i]&np.isfinite(p)&np.isfinite(D[i]);n=int(qmask.sum());d=D[i][qmask];z=p[qmask];assert n>=1000;d10,d90=np.quantile(d,[.1,.9]);z10,z90=np.quantile(z,[.1,.9]);assert d90>d10 and z90>z10;scale=float((z90-z10)/(d90-d10));off=float(np.median(z)-scale*np.median(d));raw=D[i].astype(float)*scale+off;valid=np.isfinite(raw)&(raw>=-span/2)&(raw<=span/2)&m[i];r=np.where(valid,raw,np.nan);output.append(r);cal.append({'view':i+1,'mask_and_proxy_calibration_pixels':n,'relative_p10_p90':[float(d10),float(d90)],'proxy_depth_p10_p90_m':[float(z10),float(z90)],'relative_median':float(np.median(d)),'proxy_depth_median_m':float(np.median(z)),'positive_scale_m_per_rel':scale,'offset_m':off,'out_of_known_camera_bounds_native_pixels':int((m[i]&~valid).sum())});l=labels[i,y[ix],x[ix]];ok=(l==K+1)|safe[i,y[ix],x[ix]];np.add.at(votes,(ix[ok],l[ok]),1)
Dcal=np.asarray(output);proxy=np.asarray(proxy);seen=votes.sum(1)>0;PA=P[seen];LA=np.argmax(votes[seen],axis=1).astype(np.uint8);np.savez_compressed(O/'A-safe-support.npz',points=PA,labels=LA);np.savez_compressed(O/'D-calibrated-depth.npz',calibrated_depth_m=Dcal,raw_relative=D,proxy_depth_m=proxy,safe_target=safe);receipt={'schema':'e16-D-silhouette-only-relative-gauge','training_mask_and_known_camera_only':True,'no_native_depth_truth_calibration':True,'camera_sha256':sha(E/'train/camera.json'),'safe_mask_sha256':rec['safe_mask_sha256'],'all_calibrations':cal,'D_calibrated_sha256':sha(O/'D-calibrated-depth.npz'),'A_safe_support_sha256':sha(O/'A-safe-support.npz')};(O/'silhouette-gauge.json').write_text(json.dumps(receipt,indent=2,sort_keys=True,allow_nan=False)+'\n');print('silhouette-only gauge frozen',sha(O/'silhouette-gauge.json'),flush=True)
# Only now open native metric evaluator, not used in gauge or relative inference.
sys.path.insert(0,str(C));import ordinal as ordq;native=ordq.depth;native_ids=ordq.native;true_target=np.isin(native_ids,cfg['selected_original_source_ids']);B=np.load(E/'train/B-visible-depth.npz',allow_pickle=False);assert np.array_equal(native[true_target],B['depth_camera_m'][true_target]);assert np.array_equal(m,native_ids>0)

def err(x,y,v):
 d=(x[v]-y[v])*1000;return {'n':len(d),'mae_mm':float(np.abs(d).mean())if len(d)else None,'rmse_mm':float(np.sqrt(np.mean(d*d)))if len(d)else None,'p90_abs_mm':float(np.percentile(np.abs(d),90))if len(d)else None,'mean_signed_bias_mm':float(d.mean())if len(d)else None}

def support(depth):
 pp=[];ll=[]
 for i,c in enumerate(cfg['train_views']):
  use=safe[i]&np.isfinite(depth[i]);y,x=np.nonzero(use);s=N/c['picture_height_m'];v=np.c_[((x+.5)-N/2)/s,(N/2-(y+.5))/s,depth[i][use]];pp.append(np.asarray(c['target_m'])+v@np.asarray(c['axes_right_up_back']));ll.append(labels[i][use])
 p=np.vstack(pp);l=np.concatenate(ll);keys=np.c_[np.rint(p*1e7).astype(np.int64),l];_,ii=np.unique(keys,axis=0,return_index=True);ii.sort();return p[ii],l[ii]
PB,LB=support(B['depth_camera_m']);PD,LD=support(Dcal);np.savez_compressed(O/'B-safe-native-depth-support.npz',points=PB,labels=LB);np.savez_compressed(O/'D-safe-estimated-depth-support.npz',points=PD,labels=LD);match=[];per=[]
for i,g in enumerate(cfg['selected_original_source_ids'],1):
 z=(labels==i)&safe;v=z&np.isfinite(Dcal);per.append({'id':i,'native_mass':g,'safe_native_target_pixels':int(z.sum()),'valid_estimated_pixels':int(v.sum()),'coverage':float(v.sum()/z.sum()),**err(Dcal,native,v)});ac=int(np.sum(LA==i));bc=int(np.sum(LB==i));dc=int(np.sum(LD==i));match.append({'id':i,'native_mass':g,'A_safe_support_points':ac,'B_safe_support_points':bc,'D_safe_support_points':dc,'matched_sample_cap':min(120,ac,bc,dc)})
valid=np.isfinite(Dcal)&safe;target=err(Dcal,native,valid);cov=float(valid.sum()/safe.sum());full=err(Dcal,native,m&np.isfinite(Dcal));Cmap=np.load(C/'qualification/C-depth-packet.npz',allow_pickle=False)['depth_camera_m'];common=valid&np.isfinite(Cmap);Ccomp={'scope':'Descriptive original C vs D at same safe source pixels jointly valid, never requalify C','joint_pixels':int(common.sum()),'C_absolute':err(Cmap,native,common),'D_absolute':err(Dcal,native,common)};gates={'safe_target_pooled_each_lock_coverage_ge90':cov>=.90 and all(x['coverage']>=.90 for x in per),'safe_target_metric_MAE_le15mm':target['mae_mm']is not None and target['mae_mm']<=15,'safe_target_metric_p90_le35mm':target['p90_abs_mm']is not None and target['p90_abs_mm']<=35,'safe_target_abs_bias_le10mm':target['mean_signed_bias_mm']is not None and abs(target['mean_signed_bias_mm'])<=10,'safe_each_target_MAE_le25mm':all(x['mae_mm']is not None and x['mae_mm']<=25 for x in per),'all_silhouette_only_calibrations_valid':len(cal)==6,'matched_support_at_least18_every_target':all(x['matched_sample_cap']>=18 for x in match)}
# Same predefined ordinal diagnostic as C on all original local actual visible pairs with D invalid uncovered.
ordres={}
for mode,th in {'same_lock':[2,5],'cross_selected_targets':[5,10],'cross_target_context':[5,10]}.items():
 ordres[mode]={}
 for t in th:
  z=ordq.pair_stats(Dcal,mode,t);z['per_view']=[ordq.pair_stats(Dcal,mode,t,view=i)for i in range(6)]
  if mode=='same_lock':z['per_target']={str(g):ordq.pair_stats(Dcal,mode,t,lock=g)for g in cfg['selected_original_source_ids']}
  ordres[mode][str(t)]=z
res={'schema':'e16-D-relative-depth-qualification-v1','silhouette_only_gauge_receipt_sha256':sha(O/'silhouette-gauge.json'),'actual_inference_receipt_sha256':sha(H/'inference/inference-receipt.json'),'native_source_safe_mask_receipt_sha256':sha(H/'prepared/receipt.json'),'same_safe_source_support_count':int(safe.sum()),'D_safe_target_valid_count':int(valid.sum()),'D_safe_target_coverage':cov,'D_native_safe_target_errors':target,'D_whole_actual_visible_errors':full,'per_target':per,'C_vs_D_common_safe_pixels':Ccomp,'ordinal_relative_positive_affine_separate':ordres,'matched_safe_support':match,'gates':gates,'admitted':all(gates.values())};(O/'result.json').write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n');print('D actual qualification',sha(O/'result.json'),gates,'target',target,'safe coverage',cov,'C/D common',Ccomp,'support',match,flush=True);print('ordinal strong',[(k,v[str(max(map(int,v)))]['eligible_pairs'],v[str(max(map(int,v)))]['correct_among_covered'],v[str(max(map(int,v)))]['descriptive_ordinal_support'])for k,v in ordres.items()])
# Actual source/relative prediction metric gauge, truth and error. Figures only, no raw model or depth arrays published.
Psize=240;g=9;W=4*(Psize+g)+g;Y=65+6*(Psize+25)+20;board=Image.new('RGB',(W,Y),'#f5f3ee');dd=ImageDraw.Draw(board);font='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';F=ImageFont.truetype(font,20);sm=ImageFont.truetype(font,14);dd.text((10,8),'Q3/e16-D — Actual CPU relative depth → silhouette gauge → native error',font=F,fill='#263d52')
for j,t in enumerate(('Actual source render','D silhouette-gauged estimated depth','Actual native metric depth (truth)','Absolute error 0→60mm red')):dd.text((g+j*(Psize+g),38),t,font=sm,fill='#263d52')
def gray(z):
 valid=np.isfinite(z);im=np.full(z.shape+(3,),255,np.uint8);v=np.clip(128+z[valid]/span*224,16,240).astype(np.uint8);im[valid]=np.repeat(v[:,None],3,1);return im
for i,c in enumerate(cfg['train_views']):
 y0=65+i*(Psize+25);dd.text((g,y0),f'{c["yaw_deg"]:g}°',font=sm,fill='#263d52');rgb=np.array(Image.open(H/'prepared'/f'rgb-{i+1}.png').convert('RGB'));n=native[i];d=Dcal[i];valid=np.isfinite(n)&np.isfinite(d);im=np.full((N,N,3),255,np.uint8);im[np.isfinite(n)]=[65,65,75];err0=np.clip(np.abs(n[valid]-d[valid])*1000/60,0,1);im[valid]=np.stack([55+200*err0,170*(1-err0),110*(1-err0)],1).astype(np.uint8)
 for j,z in enumerate((rgb,gray(d),gray(n),im)):board.paste(Image.fromarray(z).resize((Psize,Psize),Image.Resampling.NEAREST if j>0 else Image.Resampling.LANCZOS),(g+j*(Psize+g),y0+18))
board.save(O/'actual-depth-predictor-comparison.jpg',quality=94,optimize=True)
