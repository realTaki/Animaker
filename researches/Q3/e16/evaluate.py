"""Independent post-fit source truth and fresh held camera evaluation; no source geometry in fitter."""
from pathlib import Path
import sys,json,hashlib,itertools,collections,os
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.spatial import cKDTree
H=Path(__file__).resolve().parent;E=Path(os.environ['ANIMAKE_E13_REPLAY']).resolve(strict=True);E11=Path(os.environ['ANIMAKE_E11_REPLAY']).resolve(strict=True);sys.path.insert(0,str(E11/'frozen'));from strict_crossing_gate import cross_exact,exact
from hjt_eval_kit import sample_surface_points,symmetric_surface_metrics
from render_views import Camera,raster,clay
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();fit=json.loads((H/'fit/fit-receipt.json').read_text());cfg=json.loads((H/'train/camera.json').read_text());assert fit['camera_sha256']==sha(H/'train/camera.json');K=cfg['K'];assert fit['exact_same_train_labels_and_masks']
A=np.load(H/'fit/A-triangles.npy',allow_pickle=False);AI=np.load(H/'fit/A-ids.npy',allow_pickle=False);B=np.load(H/'fit/B-triangles.npy',allow_pickle=False);BI=np.load(H/'fit/B-ids.npy',allow_pickle=False);assert sha(H/'fit/A-triangles.npy')==fit['A_mesh_sha256'] and sha(H/'fit/B-triangles.npy')==fit['B_mesh_sha256'] and sha(H/'fit/A-ids.npy')==fit['A_group_ids_sha256'] and sha(H/'fit/B-ids.npy')==fit['B_group_ids_sha256'];assert len(A)==len(B)==64*fit['K_fit_both']
# Actual native source file loaded ONLY now, after candidate artifacts sealed.
src=(E/'audit.py').read_text();ns={'__file__':str(E/'audit.py')};exec(compile(src.split('# Actual source-visible charts')[0],str(E/'audit.py'),'exec'),ns);assert ns['rawsha']==cfg['akane_fbx_sha256'];P,T,al=ns['AP'],ns['AT'],ns['al'];gt=P[T];G=np.full(len(gt),K+1,np.uint8)
for i,g in enumerate(cfg['selected_original_source_ids'],1):G[al[2]==g-1]=i;assert np.sum(G==i)==133
ctx=gt[G==K+1];CI=np.full(len(ctx),K+1,np.uint8);source_target=gt[G<=K];SI=G[G<=K];target=np.asarray(cfg['target_m']);span=cfg['span_m'];height=cfg['H_m'];O=H/'actual-eval';assert not O.exists();O.mkdir(mode=0o700)

def render(T,I,y,p,S=512):
 c=Camera(target,span,y,p,(S,S));P=T.reshape(-1,3);F=np.arange(len(T)*3).reshape(-1,3);hit,_,d=raster(c(P),F,c.size,one_sided=False);m=hit>=0;q=np.zeros((S,S),np.uint8);q[m]=I[hit[m]];return q,np.where(m,d,np.inf),hit,c

def safe_div(a,b):return float(a/b)if b else None

def split(T,I,cams):
 full=np.concatenate([T,ctx]);IDs=np.concatenate([I,CI]);C=np.zeros((K+2,K+2),np.int64);rows=[];diffsum=0;ndiff=0
 for y,p in cams:
  true,d0,*_=render(gt,G,y,p);pred,d1,*_=render(full,IDs,y,p);m=true>0;n=pred>0;valid=(true>=1)&(true<=K)&(true==pred);N=int(valid.sum());ds=float(np.abs(d0[valid]-d1[valid]).sum());diffsum+=ds;ndiff+=N;np.add.at(C,(true.ravel(),pred.ravel()),1);rows.append({'yaw':y,'pitch':p,'whole_silhouette_iou':float((m&n).sum()/(m|n).sum()),'target_same_id_pixels':N,'target_same_id_depth_mae_mm':1000*ds/N if N else None})
 per=[]
 for i,g in enumerate(cfg['selected_original_source_ids'],1):
  s=int(C[i,:].sum());v=int(C[:,i].sum());w=int(C[i,i]);per.append({'id':i,'native_mass':g,'true_visible':s,'pred_visible':v,'match':w,'iou':safe_div(w,s+v-w),'recall':safe_div(w,s),'precision':safe_div(w,v)})
 return {'views':rows,'pooled_macro_target_iou':float(np.mean([q['iou']if q['iou']is not None else 0 for q in per])),'macro_target_recall':float(np.mean([q['recall']if q['recall']is not None else 0 for q in per])),'pooled_correct_target_depth_mae_mm':1000*diffsum/ndiff if ndiff else None,'whole_silhouette_iou_mean':float(np.mean([q['whole_silhouette_iou']for q in rows])),'per_target':per,'confusion':C.tolist()}

def topo(T):
 if not len(T):return None
 P,ix=np.unique(T.reshape(-1,3),axis=0,return_inverse=True);F=ix.reshape(-1,3);e=collections.Counter(tuple(sorted((int(a),int(b))))for f in F for a,b in zip(f,np.roll(f,-1)));return {'triangles':len(T),'vertices':len(P),'boundary_edges':sum(x==1 for x in e.values()),'nonmanifold_edges':sum(x>2 for x in e.values()),'self_nonadjacent_strict_crossing_pairs':len(exact(P,F,np.ones(len(F),bool)))}

def geometry(T,I):
 per=[]
 for i,g in enumerate(cfg['selected_original_source_ids'],1):
  x=source_target[SI==i];y=T[I==i];a=sample_surface_points(x,3000,42)
  if not len(y):per.append({'id':i,'native_mass':g,'status':'missing target counted as failed qualification'});continue
  b=sample_surface_points(y,3000,42);s=symmetric_surface_metrics(a,b,height);per.append({'id':i,'native_mass':g,'source_triangles':len(x),'candidate_triangles':len(y),'surface':s,'sym_rms_mm':float(s['sym_rms_over_H']*height*1000),'source_extent_xyz_mm':(np.ptp(x.reshape(-1,3),axis=0)*1000).tolist(),'candidate_extent_xyz_mm':(np.ptp(y.reshape(-1,3),axis=0)*1000).tolist(),'topology':topo(y)})
 valid=[q for q in per if 'surface'in q];return {'targets':per,'all_targets_present':len(valid)==K,'mean_target_sym_rms_H':float(np.mean([q['surface']['sym_rms_over_H']for q in valid]))if len(valid)==K else None,'mean_target_sym_rms_mm':float(np.mean([q['sym_rms_mm']for q in valid]))if len(valid)==K else None}

def hits(x,y):return len(cross_exact(x.reshape(-1,3),np.arange(len(x)*3).reshape(-1,3),y.reshape(-1,3),np.arange(len(y)*3).reshape(-1,3)))if len(x)and len(y)else None

def contacts(T,I):
 q=[];count=0;pairs=0;cats=0;for_ctx=0
 for a in range(1,K+1):
  x=T[I==a]
  for b in range(a+1,K+2):
   y=ctx if b==K+1 else T[I==b];n=hits(x,y);op=len(x)*len(y);q.append({'a':a,'b':'native context'if b==K+1 else b,'strict_pairs':n,'triangle_pair_opportunities':op});count+=n or 0;pairs+=op;cats+=bool(n);for_ctx+=(n or 0)if b==K+1 else 0
 return {'target_incident_strict_crossings':count,'target_context_strict_crossings':for_ctx,'target_target_strict_crossings':count-for_ctx,'pair_categories':cats,'pair_opportunities':pairs,'strict_pairs_per1000':1000*count/pairs if pairs else None,'pairs':q}

held=cfg['held_cameras_spec_only'];train=[(c['yaw_deg'],c['pitch_deg'])for c in cfg['train_views']];srcct=contacts(source_target,SI);origin={'true_targets':[{'id':i,'source_mass':g,'topology':topo(source_target[SI==i])}for i,g in enumerate(cfg['selected_original_source_ids'],1)],'contacts':srcct,'true_context_triangles':len(ctx),'source_target_triangles':len(source_target)};arms={}
for name,T,I in [('A_mask_ids',A,AI),('B_visible_depth',B,BI)]:
 print('actual held evaluation',name,flush=True);arms[name]={'triangles':len(T),'held':split(T,I,held),'train':split(T,I,train),'geometry':geometry(T,I),'contacts':contacts(T,I)}
a,b=arms['A_mask_ids'],arms['B_visible_depth'];delta=b['held']['pooled_macro_target_iou']-a['held']['pooled_macro_target_iou'];recall=[((y['recall']or 0)-(x['recall']or 0))for x,y in zip(a['held']['per_target'],b['held']['per_target'])];rma=a['geometry']['mean_target_sym_rms_H'];rmb=b['geometry']['mean_target_sym_rms_H'];reduction=1-rmb/rma if rma and rmb is not None else None;xa=a['contacts']['target_incident_strict_crossings'];xb=b['contacts']['target_incident_strict_crossings'];selfs=[q.get('topology',{}).get('self_nonadjacent_strict_crossing_pairs')for q in b['geometry']['targets']];gates={'held_target_macro_iou_gain_ge10pp':delta>=.10,'at_least_K_minus1_recall_improved':sum(x>0 for x in recall)>=K-1,'mean_target_sym_RMS_H_reduction_ge20pct':reduction is not None and reduction>=.20,'target_incident_crossings_le110pct_A':xb<=1.10*xa,'B_all_targets_and_no_nonadjacent_self_crossing':len(selfs)==K and all(x==0 for x in selfs)};res={'schema':'Q3-e16-actual-visible-depth-observation-v1','actual_native_source_sha256':ns['rawsha'],'source_camera_sha256':sha(H/'train/camera.json'),'frozen_fit_receipt_sha256':sha(H/'fit/fit-receipt.json'),'selected_actual_native_ids':cfg['selected_original_source_ids'],'source':origin,'arms':arms,'actual_delta':{'held_macro_iou':delta,'held_recall_per_target':recall,'relative_mean_surface_rms_reduction':reduction,'target_incident_crossings_A':xa,'target_incident_crossings_B':xb,'B_target_self_crossings':selfs},'primary_gates':gates,'primary_pass':all(gates.values()),'scope':'Evaluator inserts reconstructed selected target strips into fixed actual native source residual context. Source 3D and held views accessed only after both fits. B depth is actual visible training raster, no hidden source depth, not practical RGB-only reconstruction.'};(O/'result.json').write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
# Actual source/evaluated full occlusion board, not artist render.
colors=np.array([[255,255,255],[197,55,99],[0,161,179],[240,160,40],[102,122,222],[0,166,106],[138,144,157]],np.uint8);assert K==5

def pict(T,I,y,p,S,clay_shade=True):
 lab,dep,hit,c=render(T,I,y,p,S);m=lab>0;im=np.full((S,S,3),255,np.uint8);im[m]=colors[lab[m]]
 if clay_shade:
  q=clay(T.reshape(-1,3),np.arange(len(T)*3).reshape(-1,3),hit,c);shade=np.maximum(q[:,:,0]/226,.50);im[m]=(im[m]*shade[m,None]).astype(np.uint8)
 return Image.fromarray(im)
fullA=np.concatenate([A,ctx]);fullAI=np.concatenate([AI,CI]);fullB=np.concatenate([B,ctx]);fullBI=np.concatenate([BI,CI]);views=[(45,0),(-90,0),(75,0),(-120,0)];M=[('Actual source truth',gt,G),('A silhouette + observed ID',fullA,fullAI),('B same ID + actual observed depth',fullB,fullBI)];S=340;g=13;Y=68+3*(S+27)+18;W=4*(S+g)+g;board=Image.new('RGB',(W,Y),'#f5f3ee');D=ImageDraw.Draw(board);font='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';F=ImageFont.truetype(font,23);sm=ImageFont.truetype(font,15);D.text((g,8),'Q3/e16 — Native visible depth on five fresh actual open accents',font=F,fill='#263b4d');D.text((g,38),'Fixed native non-target context in evaluator only. First two training, latter two fresh held.',font=sm,fill='#263b4d')
for i,(name,T,I)in enumerate(M):
 y0=66+i*(S+27);D.text((g,y0),name,font=sm,fill='#263b4d')
 for j,(yaw,pitch)in enumerate(views):
  x=g+j*(S+g);board.paste(pict(T,I,yaw,pitch,S),(x,y0+21));D.text((x+3,y0+22),f'{yaw:g}°',font=sm,fill='#263b4d')
board.save(O/'actual-comparison.jpg',quality=94,optimize=True)
# Isolated target geometry after fit only. Exact same source camera gauge, larger diagnostic crop optional.
models=[('Actual source (five true independent open accents)',source_target,SI),('A mask-only proxy sheets',A,AI),('B observed-depth sheets',B,BI)];isolated=Image.new('RGB',(W,Y),'#f5f3ee');D=ImageDraw.Draw(isolated);D.text((g,8),'Evaluator-only isolated target geometry, after fitting',font=F,fill='#263b4d');D.text((g,38),'Same source camera framing. Actual hidden/isolated surfaces never supplied as inputs.',font=sm,fill='#263b4d')
for i,(name,T,I)in enumerate(models):
 y0=66+i*(S+27);D.text((g,y0),name,font=sm,fill='#263b4d')
 for j,(yaw,pitch)in enumerate(views):
  x=g+j*(S+g);isolated.paste(pict(T,I,yaw,pitch,S),(x,y0+21));D.text((x+3,y0+22),f'{yaw:g}°',font=sm,fill='#263b4d')
isolated.save(O/'actual-isolated-diagnostic.jpg',quality=94,optimize=True)
print('result',sha(O/'result.json'),'gates',gates,'delta',res['actual_delta']);print('arms',[(k,v['held']['pooled_macro_target_iou'],v['held']['macro_target_recall'],v['geometry']['mean_target_sym_rms_mm'],v['held']['pooled_correct_target_depth_mae_mm'],v['contacts']['target_incident_strict_crossings'])for k,v in arms.items()]);print('source native crossings',srcct['target_incident_strict_crossings'],'comparison',sha(O/'actual-comparison.jpg'),'isolated',sha(O/'actual-isolated-diagnostic.jpg'))
