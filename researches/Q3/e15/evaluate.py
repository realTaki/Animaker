"""Source and held evaluation only after independent fixed candidate fit has sealed."""
from pathlib import Path
import sys,json,hashlib,itertools,collections,os
import numpy as np
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw,ImageFont
H=Path(__file__).resolve().parent;E=Path(os.environ['ANIMAKE_E11_REPLAY']).resolve(strict=True);E10=Path(os.environ['ANIMAKE_E10_REPLAY']).resolve(strict=True);sys.path.insert(0,str(E/'frozen'))
from render_views import raster
from compositional_hair import camera_basis
from hjt_eval_kit import sample_surface_points,symmetric_surface_metrics
from strict_crossing_gate import cross_exact,exact
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();cfg=json.loads((E/'camera.json').read_text());C=H/'fit';r=json.loads((C/'fit-receipt.json').read_text());assert r['same_proxy_exact'] and r['same_original_A_exact'];O=H/'actual-eval';assert not O.exists();O.mkdir(mode=0o700)
A=np.load(C/'A/triangles.npy',allow_pickle=False);AI=np.load(C/'A/group-id.npy',allow_pickle=False);B=np.load(C/'B/triangles.npy',allow_pickle=False);BI=np.load(C/'B/group-id.npy',allow_pickle=False);assert [sha(C/'A/triangles.npy'),sha(C/'A/group-id.npy')]==r['original_A_arrays_sha256'] and [sha(C/'B/triangles.npy'),sha(C/'B/group-id.npy')]==r['B_arrays_sha256'];assert all(np.array_equal(A[AI==g],B[BI==g])for g in (1,5,6,7));GT=np.load(E10/'private_eval/truth_triangles.npy',allow_pickle=False);GI=np.repeat(np.arange(1,8,dtype=np.uint8),[q['triangles']for q in cfg['isolation']]);assert GT.shape==(2345,3,3);tg=(2,3,4);target=np.array(cfg['target_m']);scale=cfg['evaluation_scale_px_per_m'];height=cfg['H_m'];N=512

def render(T,I,y,p,N=512):
 axes=camera_basis(y,p);u,v,w=axes;X=T.reshape(-1,3)-target;sc=N*.8/cfg['span_m'];proj=np.stack([N/2+sc*(X@u),N/2-sc*(X@v),X@w],-1);hit,bar,near=raster(proj,np.arange(len(T)*3).reshape(-1,3),(N,N),one_sided=False);m=hit>=0;lab=np.zeros_like(hit,np.uint8);lab[m]=I[hit[m]];return lab,np.where(m,-near,np.inf),hit,axes

def safe_div(a,b):return float(a/b) if b else None

def split(T,I,name,cams):
 C=np.zeros((8,8),np.int64);rows=[];target_depth=[]
 for j,(y,p)in enumerate(cams,1):
  truth=np.load(E/'private_eval'/f'{name}-{j}-visible-label.npy',allow_pickle=False);old=np.load(E10/'private_eval'/f'{name}-{j}.npz',allow_pickle=False);assert np.array_equal(truth>0,old['mask']);pred,dep,_,_=render(T,I,y,p);m=truth>0;n=pred>0;common=m&n;tc=np.isin(truth,tg)&(truth==pred);np.add.at(C,(truth.ravel(),pred.ravel()),1);td=float(np.mean(np.abs(dep[tc]-old['depth'][tc]))/height)if tc.any()else None
  rows.append({'yaw':y,'pitch':p,'silhouette_iou':float(common.sum()/(m|n).sum()),'depth_mae_over_H':float(np.mean(np.abs(dep[common]-old['depth'][common]))/height)if common.any()else None,'target_same_id_depth_mae_over_H':td,'target_same_id_pixels':int(tc.sum()),'common_label_accuracy':float(((truth==pred)&common).sum()/common.sum())if common.any()else None})
 per=[]
 for g in range(1,8):
  s=int(C[g,:].sum());v=int(C[:,g].sum());h=int(C[g,g]);per.append({'id':g,'source_visible_pixels':s,'predicted_visible_pixels':v,'intersection':h,'iou':safe_div(h,s+v-h),'recall':safe_div(h,s),'precision':safe_div(h,v)})
 return {'n':len(rows),'silhouette_iou_mean':float(np.mean([q['silhouette_iou']for q in rows])),'full_common_depth_mae_over_H':float(np.mean([q['depth_mae_over_H']for q in rows if q['depth_mae_over_H']is not None])),'target_same_id_depth_mae_over_H':float(np.mean([q['target_same_id_depth_mae_over_H']for q in rows if q['target_same_id_depth_mae_over_H']is not None])),'target_macro_visible_iou':float(np.mean([per[g-1]['iou']for g in tg])),'whole_macro_visible_iou':float(np.mean([q['iou']for q in per if q['iou']is not None])),'components':per,'per_view':rows,'truth_pred_intersections':C.tolist()}

def contacts(T,I):
 out={};count=0;opportunities=0;categories=0;total=0
 for a,b in itertools.combinations(range(1,8),2):
  x=T[I==a];y=T[I==b];v=len(cross_exact(x.reshape(-1,3),np.arange(len(x)*3).reshape(-1,3),y.reshape(-1,3),np.arange(len(y)*3).reshape(-1,3)));total+=v;is_target=a in tg or b in tg
  if is_target:count+=v;opportunities+=len(x)*len(y);categories+=bool(v)
  out[f'{a}-{b}']={'strict_crossings':v,'triangle_pairs':len(x)*len(y),'target_incident':is_target}
 return {'by_pair':out,'all_crossings':total,'target_incident_crossings':count,'target_pair_categories':categories,'target_triangle_pair_opportunities':opportunities,'target_crossings_per1000_triangle_pairs':1000*count/opportunities}

def topology(T):
 P,ix=np.unique(T.reshape(-1,3),axis=0,return_inverse=True);F=ix.reshape(-1,3);edges=collections.Counter(tuple(sorted((int(a),int(b))))for t in F for a,b in zip(t,np.roll(t,-1)));chosen=np.ones(len(F),bool);return {'vertices':len(P),'triangles':len(F),'boundary_edges':sum(x==1 for x in edges.values()),'nonmanifold_edges':sum(x>2 for x in edges.values()),'strict_nonadjacent_self_crossing_pairs':len(exact(P,F,chosen))}

def geometry(T,I):
 per=[]
 for g in tg:
  x=GT[GI==g];y=T[I==g];a=sample_surface_points(x,3000,42);b=sample_surface_points(y,3000,42);tree=cKDTree(b);tip=a[a[:,2]<=np.quantile(a[:,2],.05)];root=a[a[:,2]>=np.quantile(a[:,2],.95)];z=symmetric_surface_metrics(a,b,height);per.append({'id':g,'source_triangles':int(len(x)),'candidate_triangles':int(len(y)),'surface':z,'source_tip_to_candidate_rms_H':float(np.sqrt(np.mean(tree.query(tip)[0]**2))/height),'source_root_to_candidate_rms_H':float(np.sqrt(np.mean(tree.query(root)[0]**2))/height),'source_z_extent_m':float(np.ptp(x[:,:,2])),'predicted_z_extent_m':float(np.ptp(y[:,:,2])),'topology':topology(y)})
 full=symmetric_surface_metrics(sample_surface_points(GT,15000,42),sample_surface_points(T,15000,42),height);return {'per_target':per,'mean_target_sym_rms_over_H':float(np.mean([q['surface']['sym_rms_over_H']for q in per])),'whole_surface':full}

splits={'train-truth':[(x,0)for x in cfg['fit_yaws']],'held11':cfg['held11'],'held8':cfg['held8']};arms={}
for name,T,I in [('A_convex',A,AI),('B_thin_sheet',B,BI)]:
 print('actual eval',name,flush=True);arms[name]={'triangles':len(T),'splits':{k:split(T,I,k,cs)for k,cs in splits.items()},'geometry':geometry(T,I),'contacts':contacts(T,I)}
source={'triangle_count':len(GT),'target_topology':{str(g):topology(GT[GI==g])for g in tg},'contacts':contacts(GT,GI),'scope':'Source truth solely here, collision count not art quality or physical simulation.'}
a,b=arms['A_convex'],arms['B_thin_sheet'];m=a['splits']['held11'];n=b['splits']['held11'];iou=n['target_macro_visible_iou']-m['target_macro_visible_iou'];recall=[n['components'][g-1]['recall']-m['components'][g-1]['recall']for g in tg];rms=b['geometry']['mean_target_sym_rms_over_H']-a['geometry']['mean_target_sym_rms_over_H'];contacts_reduction=1-b['contacts']['target_incident_crossings']/max(1,a['contacts']['target_incident_crossings']);self_cross=[x['topology']['strict_nonadjacent_self_crossing_pairs']for x in b['geometry']['per_target']]
gates={'held11_target_macro_iou_decline_le02':iou>=-.02,'each_target_held11_recall_decline_le05':all(x>=-.05 for x in recall),'target_mean_sym_surface_rms_H_increase_le005':rms<=.005,'target_incident_crossings_reduction_ge25pct':contacts_reduction>=.25,'B_no_nonadjacent_strict_self_crossing':all(x==0 for x in self_cross)}
result={'schema':'Q3-e15-thin-lock-comparison-v1','actual_source_truth_sha256':sha(E10/'private_eval/truth_triangles.npy'),'fit_receipt_sha256':sha(C/'fit-receipt.json'),'camera_sha256':sha(E/'camera.json'),'source':source,'arms':arms,'actual_delta':{'held11_target_macro_iou':iou,'held11_per_target_recall':recall,'mean_target_sym_surface_rms_H':rms,'target_incident_crossings_relative_reduction':contacts_reduction,'B_self_crossings':self_cross},'primary_gates':gates,'primary_pass':all(gates.values()),'contact_caveat':'strict crossings exclude coplanar/tangent contacts; count affects tessellation; unchanged volumetric outer context remains. Source-native intersections not automatically unacceptable.'};(O/'result.json').write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')
# Actual whole-source context and side-by-side focused target visibility. Gray other groups not removed from z-buffer.
colors=np.array([[255,255,255],[138,144,157],[197,55,99],[43,162,178],[221,158,45],[138,144,157],[138,144,157],[138,144,157]],np.uint8)
def pict(T,I,y,p,S):
 lab,dep,hit,ax=render(T,I,y,p,S);m=hit>=0;r,u,f=ax;n=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]);n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-30);q=np.stack([n@r,n@u,n@f],axis=-1);q=np.where(q[:,2:]<0,-q,q);l=np.array([-.35,.55,.76]);l/=np.linalg.norm(l);sh=.53+.47*np.clip(q@l,0,1);im=np.full((S,S,3),255,np.uint8);im[m]=(colors[lab[m]]*sh[hit[m],None]).astype(np.uint8);return Image.fromarray(im)
views=[(0,0),(90,0),(22.5,0),(0,25)];models=[('Native actual source — target strips in color',GT,GI),('A prior convex — same visible support',A,AI),('B open thin crescent — target strips replaced only',B,BI)];S=300;g=13;HH=75+3*(S+30)+20;WW=4*(S+g)+g;board=Image.new('RGB',(WW,HH),'#f5f3ee');d=ImageDraw.Draw(board);font='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';F=ImageFont.truetype(font,23);sm=ImageFont.truetype(font,15);d.text((13,8),'Q3/e15 — Three source-supported open strips versus convex solids',font=F,fill='#253d52');d.text((13,40),'Same camera, native full occlusion: two train, two held; gray groups unchanged between A/B.',font=sm,fill='#38586f')
for i,(name,T,I)in enumerate(models):
 y0=70+i*(S+30);d.text((g,y0),name,font=sm,fill='#253d52')
 for j,(y,p)in enumerate(views):
  x=g+j*(S+g);board.paste(pict(T,I,y,p,S),(x,y0+22));d.text((x+3,y0+23),f'{y:g}° / {p:g}°',font=sm,fill='#253d52')
board.save(O/'actual-comparison.jpg',quality=94,optimize=True)
# True three strips isolated here only as evaluator diagnostic; never used in fit.
S=270;W=4*(S+g)+g;YY=70+3*(S+26)+20;diag=Image.new('RGB',(W,YY),'#f5f3ee');dd=ImageDraw.Draw(diag);dd.text((12,10),'Evaluator-only target geometry view (isolated after fit)',font=F,fill='#253d52');dd.text((12,38),'Same exact full camera gauge. Isolated for geometry inspection, not used in training.',font=sm,fill='#38586f')
for i,(name,T,I)in enumerate(models):
 k=np.isin(I,tg);y0=67+i*(S+26);dd.text((g,y0),name,font=sm,fill='#253d52')
 for j,(y,p)in enumerate(views):
  x=g+j*(S+g);diag.paste(pict(T[k],I[k],y,p,S),(x,y0+20))
diag.save(O/'actual-isolated-diagnostic.jpg',quality=94,optimize=True)
print('RESULT',sha(O/'result.json'),'gate',gates,'delta',result['actual_delta']);print('source target crossings',source['contacts']['target_incident_crossings'],source['target_topology']);print('A/B',[(k,v['triangles'],v['splits']['held11']['target_macro_visible_iou'],v['splits']['held8']['target_macro_visible_iou'],v['geometry']['mean_target_sym_rms_over_H'],v['contacts']['target_incident_crossings'],v['contacts']['all_crossings'],v['splits']['held11']['silhouette_iou_mean'])for k,v in arms.items()]);print('figures',sha(O/'actual-comparison.jpg'),sha(O/'actual-isolated-diagnostic.jpg'))
