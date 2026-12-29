"""Post-fit-only actual native held and geometry evaluation on new cameras; exact e16 measurement functions."""
from pathlib import Path
import sys,json,hashlib,ast,collections,itertools,os
import numpy as np
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw,ImageFont
H=Path(__file__).resolve().parent;E=Path(os.environ['ANIMAKE_E16_REPLAY']).resolve(strict=True);E13=Path(os.environ['ANIMAKE_E13_REPLAY']).resolve(strict=True);E11=Path(os.environ['ANIMAKE_E11_REPLAY']).resolve(strict=True);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();R=json.loads((H/'prepared/receipt.json').read_text());F=H/'fit';f=json.loads((F/'fit-receipt.json').read_text());assert f['packet_sha256']==R['rank_packet_sha256'] and f['no_native_depth_or_held_read'];cfg=json.loads((E/'train/camera.json').read_text());K=cfg['K'];target=np.asarray(cfg['target_m']);span=cfg['span_m'];height=cfg['H_m'];assert R['camera_sha256']==sha(E/'train/camera.json');held=R['held_fresh_spec_only'];assert all(tuple(x)not in list(map(tuple,cfg['held_cameras_spec_only']))for x in held);train=[(c['yaw_deg'],c['pitch_deg'])for c in cfg['train_views']]
sys.path.insert(0,str(E11/'frozen'));from strict_crossing_gate import cross_exact,exact
from hjt_eval_kit import sample_surface_points,symmetric_surface_metrics
from render_views import Camera,raster,clay
# Actual source FBX loaded now ONLY after fit receipt pins all arrays.
src=(E13/'audit.py').read_text();ns={'__file__':str(E13/'audit.py')};exec(compile(src.split('# Actual source-visible charts')[0],str(E13/'audit.py'),'exec'),ns);assert ns['rawsha']==cfg['akane_fbx_sha256'];gt=ns['AP'][ns['AT']];G=np.full(len(gt),K+1,np.uint8)
for i,g in enumerate(cfg['selected_original_source_ids'],1):G[ns['al'][2]==g-1]=i
ctx=gt[G==K+1];CI=np.full(len(ctx),K+1,np.uint8);source_target=gt[G<=K];SI=G[G<=K]
tree=ast.parse((E/'evaluate.py').read_text());want={'render','safe_div','split','topo','geometry','hits','contacts'};exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name in want],type_ignores=[]),str(E/'evaluate.py'),'exec'),globals());arms={};models={};print('actual fresh held',held,flush=True)
for k in ('A','C','D'):
 p=F/f'{k}-triangles.npy';i=F/f'{k}-ids.npy';assert sha(p)==f['arms'][k]['mesh_sha256'] and sha(i)==f['arms'][k]['ids_sha256'];T=np.load(p,allow_pickle=False);I=np.load(i,allow_pickle=False);assert len(T)==len(I)==320;models[k]=(T,I);arms[k]={'triangles':len(T),'held':split(T,I,held),'train':split(T,I,train),'geometry':geometry(T,I),'contacts':contacts(T,I),'fit_record':f['arms'][k]};print('arm',k,'held',arms[k]['held']['pooled_macro_target_iou'],flush=True)
A=arms['A'];deltas={}
for k in ('C','D'):
 b=arms[k];di=b['held']['pooled_macro_target_iou']-A['held']['pooled_macro_target_iou'];dr=b['geometry']['mean_target_sym_rms_H']-A['geometry']['mean_target_sym_rms_H'];rec=[y['recall']-x['recall']for x,y in zip(A['held']['per_target'],b['held']['per_target'])];cntA=A['contacts']['target_incident_strict_crossings'];cntB=b['contacts']['target_incident_strict_crossings'];rank=f['arms'][k]['relative_rank_loss_reduction_vs_A'];selfs=[v['topology']['self_nonadjacent_strict_crossing_pairs']for v in b['geometry']['targets']];gates={'fresh_held_macro_gain_ge05':di>=.05,'mean_true_geom_RMS_H_worsening_le005':dr<=.005,'at_least4_of5_recall_not_decline_gt05':sum(v>=-.05 for v in rec)>=4,'target_contacts_le110pct_A':cntB<=1.10*cntA,'no_nonadjacent_self_crossing':all(x==0 for x in selfs),'same_selected_rank_loss_reduction_ge10pct':rank is not None and rank>=.10};deltas[k]={'fresh_held_macro_iou_gain':di,'mean_true_target_RMS_H_delta':dr,'per_target_recall_delta':rec,'target_incident_crossings_A':cntA,'target_incident_crossings_B':cntB,'B_self_crossings':selfs,'rank_loss_relative_reduction_vs_A':rank,'primary_gates':gates,'pass':all(gates.values())}
source={'selected_actual_native_target_triangles':len(source_target),'true_source_context_triangles':len(ctx),'target_source_native_contacts':contacts(source_target,SI)};O=H/'actual-eval';assert not O.exists();O.mkdir(mode=0o700);out={'schema':'Q3-e17-actual-rank-only-fresh-held-v1','fit_receipt_sha256':sha(F/'fit-receipt.json'),'original_packet_sha256':R['rank_packet_sha256'],'actual_native_source_sha256':ns['rawsha'],'fresh_held_only_after_fit':held,'actual_source_reference':source,'arms':arms,'independent_rank_arm_delta_vs_A':deltas,'scope':'Actual native source gray non-target context evaluator-only; independent C same-lock and D context-order rank cues; both actual estimated source scalars used only sign; no actual native target depth in fit, no metric maps fitted or rank fusion.'};(O/'result.json').write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n')
colors=np.array([[255,255,255],[197,55,99],[0,161,179],[240,160,40],[102,122,222],[0,166,106],[138,144,157]],np.uint8)
def pict(T,I,y,p,S):
 lab,dep,hit,c=render(T,I,y,p,S);m=lab>0;im=np.full((S,S,3),255,np.uint8);im[m]=colors[lab[m]];q=clay(T.reshape(-1,3),np.arange(len(T)*3).reshape(-1,3),hit,c);sh=np.maximum(q[:,:,0]/226,.50);im[m]=(im[m]*sh[m,None]).astype(np.uint8);return Image.fromarray(im)
views=[(45,0),(-90,0),(82.5,0),(-127.5,0)];S=300;g=12;W=4*(S+g)+g;Y=70+4*(S+30)+18;fnt='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';F0=ImageFont.truetype(fnt,21);sm=ImageFont.truetype(fnt,15)
for isolated,name in [(False,'actual-comparison.jpg'),(True,'actual-isolated-diagnostic.jpg')]:
 im=Image.new('RGB',(W,Y),'#f5f3ee');dd=ImageDraw.Draw(im);title='Q3/e17 — Actual estimated rank constraints, fresh held views'if not isolated else 'Evaluator-only isolated target geometry (after fit)';dd.text((g,8),title,font=F0,fill='#263d52');dd.text((g,38),'Same camera and true non-target occlusion context in evaluator only; first two train, latter two fresh held.'if not isolated else 'No actual native isolated target geometry or held surfaces provided to fitter.',font=sm,fill='#263d52');M=[('Actual source native truth',source_target if isolated else gt,SI if isolated else G)]
 for a,k in [('A no rank','A'),('C same-lock ordinal cue','C'),('D target↔proxy-context ordinal cue','D')]:
  T,I=models[k];M.append((a,T if isolated else np.concatenate([T,ctx]),I if isolated else np.concatenate([I,CI])))
 for i,(name0,T,I)in enumerate(M):
  y0=68+i*(S+30);dd.text((g,y0),name0,font=sm,fill='#263d52')
  for j,(y,p)in enumerate(views):
   x=g+j*(S+g);im.paste(pict(T,I,y,p,S),(x,y0+22));dd.text((x+3,y0+23),f'{y:g}°',font=sm,fill='#263d52')
 im.save(O/name,quality=94,optimize=True)
print('RESULT',sha(O/'result.json'),'deltas',deltas);print('arms',[(k,v['held']['pooled_macro_target_iou'],v['held']['macro_target_recall'],v['geometry']['mean_target_sym_rms_mm'],v['held']['pooled_correct_target_depth_mae_mm'],v['contacts']['target_incident_strict_crossings'])for k,v in arms.items()]);print('figures',sha(O/'actual-comparison.jpg'),sha(O/'actual-isolated-diagnostic.jpg'))
