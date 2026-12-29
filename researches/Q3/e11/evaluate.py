"""Independent true-source evaluation; train-only mapping before any held read."""
from pathlib import Path
import sys,json,hashlib,itertools,os
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw,ImageFont
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE/'frozen'))
from render_views import raster
from compositional_hair import camera_basis
from hjt_eval_kit import sample_surface_points,symmetric_surface_metrics
from strict_crossing_gate import cross_exact
e10=Path(os.environ['ANIMAKE_E10_REPLAY']);cfg=json.loads((HERE/'camera.json').read_text());gt=np.load(e10/'private_eval/truth_triangles.npy',allow_pickle=False);G=np.repeat(np.arange(1,8,dtype=np.uint8),[q['triangles'] for q in cfg['isolation']])
N=512;target=np.asarray(cfg['target_m']);scale=cfg['evaluation_scale_px_per_m'];H=cfg['H_m']
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
out=HERE/'actual-eval';assert not out.exists();out.mkdir(mode=0o700)
def render(T,ids,yaw,pitch,S=N):
 r,u,f=camera_basis(yaw,pitch);X=T.reshape(-1,3)-target;sc=S*.8/cfg['span_m'];x=np.stack([S/2+sc*(X@r),S/2-sc*(X@u),X@f],axis=-1);F=np.arange(len(T)*3).reshape(-1,3)
 hit,_,near=raster(x,F,(S,S),one_sided=False);m=hit>=0;label=np.zeros((S,S),np.uint8);label[m]=ids[hit[m]]
 return label,np.where(m,-near,np.inf),hit,(r,u,f)
def mapping(T,ids):
 co=np.zeros((7,7),np.int64)
 for i,y in enumerate(cfg['fit_yaws'],1):
  true=np.load(HERE/'private_eval'/f'train-truth-{i}-visible-label.npy',allow_pickle=False);pred,*_=render(T,ids,y,0);v=(true>0)&(pred>0)
  np.add.at(co,(pred[v]-1,true[v]-1),1)
 a,b=linear_sum_assignment(-co);M={int(x+1):int(y+1) for x,y in zip(a,b,strict=True)}
 return M,co.tolist()
paths={k:HERE/'fits'/k for k in ('spatial','visible')};models={}
for arm,d in paths.items():
 rec=json.loads((d/'fit.json').read_text());assert rec['triangle_sha256']==sha(d/'triangles.npy') and rec['group_ids_sha256']==sha(d/'group-id.npy')
 T=np.load(d/'triangles.npy',allow_pickle=False);I=np.load(d/'group-id.npy',allow_pickle=False)
 assert len(T)==len(I)==rec['triangles']<=1652
 if arm=='spatial':mapping_id,conf=mapping(T,I)
 else:mapping_id={i:i for i in range(1,8)};conf=None
 mapped=np.array([mapping_id[int(x)] for x in I],np.uint8)
 models[arm]=(T,mapped,rec,mapping_id,conf)
# Freeze actual learned cluster mapping on six fit views before any held data read.
m={a:{'mapping_pred_to_source':d[3],'training_raw_intersections':d[4]} for a,d in models.items()}
(out/'train-only-mapping.json').write_text(json.dumps(m,indent=2,sort_keys=True)+'\n')
sourcepts=sample_surface_points(gt,15000,42)
def pair_contacts(T,I):
 out={}
 for a,b in itertools.combinations(range(1,8),2):
  x=T[I==a];y=T[I==b]
  if not len(x) or not len(y):v=None
  else:v=len(cross_exact(x.reshape(-1,3),np.arange(len(x)*3).reshape(-1,3),y.reshape(-1,3),np.arange(len(y)*3).reshape(-1,3)))
  out[f'{a}-{b}']=v
 return {'pair_counts':out,'strict_crossings_total':sum(v for v in out.values() if v is not None),'tested_pairs':sum(v is not None for v in out.values()),'crossing_pair_categories':sum(bool(v) for v in out.values())}
def split(T,I,name,cams):
 rows=[];inter=np.zeros(7,np.int64);union=inter.copy();trtot=inter.copy();prtot=inter.copy();labelcorrect=labelvalid=0
 for j,(y,p) in enumerate(cams,1):
  truth=np.load(HERE/'private_eval'/f'{name}-{j}-visible-label.npy',allow_pickle=False);old=np.load(e10/'private_eval'/f'{name}-{j}.npz',allow_pickle=False);assert np.array_equal(truth>0,old['mask'])
  pred,dep,*_=render(T,I,y,p);m=truth>0;n=pred>0;common=m&n
  inter+=np.bincount(truth[(truth==pred)&m],minlength=8)[1:];tr=np.bincount(truth[m],minlength=8)[1:];pr=np.bincount(pred[n],minlength=8)[1:];both=np.bincount(truth[(truth==pred)&m],minlength=8)[1:];union+=tr+pr-both;trtot+=tr;prtot+=pr;labelcorrect+=int(((truth==pred)&common).sum());labelvalid+=int(common.sum())
  rows.append({'yaw':y,'pitch':p,'silhouette_iou':float(common.sum()/(m|n).sum()),'depth_mae_over_H':float(np.mean(np.abs(dep[common]-old['depth'][common]))/H) if common.any() else None,'common_label_accuracy':float(((truth==pred)&common).sum()/common.sum()) if common.any() else None})
 per=[{'id':i+1,'source_visible_pixels':int(trtot[i]),'prediction_visible_pixels':int(prtot[i]),'iou':float(inter[i]/union[i]) if union[i] else None,'recall':float(inter[i]/trtot[i]) if trtot[i] else None} for i in range(7)]
 return {'n':len(rows),'silhouette_iou_mean':float(np.mean([z['silhouette_iou'] for z in rows])),'silhouette_iou_min':float(np.min([z['silhouette_iou'] for z in rows])),'depth_mae_over_H_mean':float(np.mean([z['depth_mae_over_H'] for z in rows if z['depth_mae_over_H'] is not None])),'pooled_common_label_accuracy':labelcorrect/labelvalid if labelvalid else None,'pooled_macro_visible_component_iou':float(np.mean([z['iou'] for z in per if z['source_visible_pixels']>0])),'components':per,'per_view':rows}
splits={'train-truth':[(x,0) for x in cfg['fit_yaws']],'held11':cfg['held11'],'held8':cfg['held8']}
def tip_metric(x,y,high):
 if len(y)==0:return None
 source=sample_surface_points(x,6000,42);pred=sample_surface_points(y,6000,42);tree=cKDTree(pred)
 threshold=np.quantile(source[:,2],.95 if high else .05);tip=source[source[:,2]>=threshold if high else source[:,2]<=threshold]
 return dict(true_tip_support_n=len(tip),true_tip_to_pred_rms_over_H=float(np.sqrt(np.mean(tree.query(tip)[0]**2))/H),extreme_z_error_mm=1000*float((y[:,:,2].max()-x[:,:,2].max()) if high else (y[:,:,2].min()-x[:,:,2].min())))
result={'schema':'animake-Q3-e11-visible-component-v1','source_truth_sha256':sha(e10/'private_eval/truth_triangles.npy'),'camera_sha256':sha(HERE/'camera.json'),'mapping_receipt_sha256':sha(out/'train-only-mapping.json'),'shared_proxy':json.loads((HERE/'fits/support.json').read_text()),'source_contacts':pair_contacts(gt,G),'source_component_triangles':[int((G==i).sum()) for i in range(1,8)],'arms':{}}
for arm,(T,I,rec,M,_) in models.items():
 S={k:split(T,I,k,cams) for k,cams in splits.items()}
 parts=[]
 for i in range(1,8):
  x=gt[G==i];y=T[I==i]
  if len(y):
   d=symmetric_surface_metrics(sample_surface_points(x,3000,42),sample_surface_points(y,3000,42),H)
  else:d=None
  parts.append({'id':i,'source_triangles':len(x),'pred_triangles':len(y),'true_surface':d})
 r={'fit':rec,'mapping':M,'splits':S,'true_surface':symmetric_surface_metrics(sourcepts,sample_surface_points(T,15000,42),H),'per_component_surface':parts,'cross_contacts':pair_contacts(T,I),'crown_tip':tip_metric(gt[G==7],T[I==7],True),'front_875T_distal_tip_proxy':tip_metric(gt[G==1],T[I==1],False)}
 result['arms'][arm]=r
a=result['arms']['spatial'];b=result['arms']['visible'];delta={'held11_macro_component_iou_gain':b['splits']['held11']['pooled_macro_visible_component_iou']-a['splits']['held11']['pooled_macro_visible_component_iou'],'true_surface_rms_H_delta':b['true_surface']['sym_rms_over_H']-a['true_surface']['sym_rms_over_H']}
result['matched_delta']=delta;result['primary_gate']={'component_gain_at_least_0_10':delta['held11_macro_component_iou_gain']>=.10,'surface_not_worse_gt_0_005':delta['true_surface_rms_H_delta']<=.005,'pass':delta['held11_macro_component_iou_gain']>=.10 and delta['true_surface_rms_H_delta']<=.005}
old=np.load(e10/'fits/native/reconstruction.npy',allow_pickle=False);assert sha(e10/'fits/native/reconstruction.npy')=='4b8c25776e1d0e35038a3b5840eba3877b8c1dd25aaeb95351780db5c3b5dfb0';er=json.loads(Path(os.environ['ANIMAKE_E10_REPORT']).read_text());result['e10_contextual_only']={'source_result_sha256':sha(Path(os.environ['ANIMAKE_E10_REPORT'])),'mesh_sha256':sha(e10/'fits/native/reconstruction.npy'),'held11_iou':er['arms']['native']['splits']['held11']['iou_mean'],'held8_iou':er['arms']['native']['splits']['held8']['iou_mean'],'true_surface':er['arms']['native']['surface_3d'],'triangles':len(old),'different_operator_no_causal_comparison':True}
(out/'result.json').write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')
# Side-by-side actual masks and neutral clay at true cameras; semantic colors fixed, no visibility cue added to fit.
colors=np.array([[255,255,255],[194,94,115],[63,151,184],[111,181,128],[231,180,80],[159,111,192],[222,121,63],[94,97,170]],np.uint8)
def pict(T,I,y,p,S=290,clay=False):
 lab,dep,hit,axes=render(T,I,y,p,S);r,u,f=axes;m=hit>=0
 if not clay:return Image.fromarray(colors[lab])
 n=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]);n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-30);C=np.stack([n@r,n@u,n@f],axis=-1);C=np.where(C[:,2:]<0,-C,C);l=np.array([-.35,.55,.76]);l/=np.linalg.norm(l);shade=.47+.53*np.clip(C@l,0,1);im=np.full((S,S,3),255,np.uint8);im[m]=(colors[lab[m]]*shade[hit[m],None]).astype(np.uint8);return Image.fromarray(im)
views=[(0,0),(90,0),(22.5,0),(0,25)];rows=[('Source visible IDs',gt,G),('e10 native shell (context)',old,np.ones(len(old),np.uint8)),('A spatial groups (train mapped)',models['spatial'][0],models['spatial'][1]),('B oracle visible groups',models['visible'][0],models['visible'][1])]
S=290;gap=18;top=62;W=(S+gap)*len(views)+gap;Hpix=top+(S+30)*len(rows)+30
im=Image.new('RGB',(W,Hpix),'#f5f3ee');D=ImageDraw.Draw(im);f='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';font=ImageFont.truetype(f,19);small=ImageFont.truetype(f,14)
D.text((gap,10),'Q3/e11 — source-free spatial vs visible-ID grouping',font=font,fill='#253d52');D.text((gap,37),'Same fixed true-camera gauge: first two training, latter two held. Color = source ID under fixed train-only mapping.',font=small,fill='#38586f')
for i,(name,T,I) in enumerate(rows):
 y0=top+i*(S+30);D.text((gap,y0),name,fill='#253d52',font=font)
 for j,(y,p) in enumerate(views):
  x=gap+j*(S+gap);im.paste(pict(T,I,y,p,S,clay=True),(x,y0+26));D.text((x+2,y0+28),f'{y:g}° / {p:g}°',font=small,fill='#253d52')
im.save(out/'actual-comparison.jpg',quality=92,optimize=True)
print('result',sha(out/'result.json'),'gate',result['primary_gate'],'delta',delta,'source contacts',result['source_contacts'])
for arm,z in result['arms'].items():print(arm,'triangles',z['fit']['triangles'],'held11 macro',z['splits']['held11']['pooled_macro_visible_component_iou'],'iou',z['splits']['held11']['silhouette_iou_mean'],'rms',z['true_surface']['sym_rms_over_H'],'depth',z['splits']['held11']['depth_mae_over_H_mean'],'contacts',z['cross_contacts']['strict_crossings_total'],'crown',z['crown_tip'],'front',z['front_875T_distal_tip_proxy'])
