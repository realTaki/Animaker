"""Independent actual patch and attached native-context held assessment; fixed omitted context."""
from pathlib import Path
import os,sys,json,hashlib
import numpy as np
from PIL import Image,ImageDraw,ImageFont
H=Path(__file__).resolve().parent;E=Path(os.environ.get('ANIMAKE_RENDER_HELPERS',H.parent/'animake-q3e11-visible-parts-62'/'frozen'));sys.path.insert(0,str(E))
from render_views import Camera,raster,clay
from hjt_eval_kit import sample_surface_points,symmetric_surface_metrics
from strict_crossing_gate import exact
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
D=H/'observed';Q=H/'fit';P=H/'private';R=json.loads((Q/'fit-index.json').read_text());A=json.loads((Q/'observation-admission.json').read_text());assert R['status']=='fit'and R['actual_no_native_geometry_read']and A['qualified']and R['admission_sha256']==sha(Q/'observation-admission.json')
for ln in (H/'observed-fit-seal.sha256').read_text().splitlines():
 h,f=ln.split(None,1);assert sha(H/f)==h
S=json.loads((P/'source-map.json').read_text());assert S['native_held_not_rendered']and sha(P/'actual-native-grid.npz')==S['actual_grid_sha256']
z=np.load(P/'actual-native-grid.npz');cam=json.loads((D/'camera.json').read_text());span=cam['picture_span_m'];center=np.array(cam['train_cameras'][0]['target_m']);V=(z['vertices']-center)/span;F=z['faces'];CT=z['omitted_context_faces'];assert len(F)==72 and len(CT)==24;whole=np.vstack([F,CT]);assert len(exact(V,whole,np.ones(len(whole),bool)))==S['actual_full_native_crossing_pairs']
Hnorm=S['actual_source_extent_m']/span;N=512;held=[Camera(center,span,y,p,(N,N)).describe()for y,p in cam['held_spec_only']]
def render(v,f,c,size=N):
 ax=np.asarray(c['axes_right_up_back']);q=v@ax.T;X=np.c_[size/2+size*q[:,0],size/2-size*q[:,1],q[:,2]];hit,_,near=raster(X,f,(size,size),one_sided=False);return hit>=0,near,hit
def iou(a,b):return float((a&b).sum()/max(1,(a|b).sum()))
O=H/'actual-eval';assert not O.exists();O.mkdir()
known={r*7+c for r in(0,1,3,5,6)for c in(0,1,3,5,6)};hidden=np.array([i for i in range(49)if i not in known]);assert len(hidden)==24
seam=np.arange(42,49);hc=np.array([2,4]);src=sample_surface_points(V[F],15000,42)
truePatch=[render(V[:49],F,c)[0]for c in held];trueWhole=[render(V,whole,c)[0]for c in held]
def turns(patch):
 q=patch.reshape(7,7,3);gt=V.reshape(9,7,3);a=q[6]-q[5];b=gt[7]-gt[6];return np.degrees(np.arccos(np.clip(np.sum(a*b,axis=1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)),-1,1)))
gtAngles=turns(V[:49]);out={};models={}
for k,q in R['arms'].items():
 f=Q/k/'mesh.npz';assert sha(f)==q['mesh_sha256'];a=np.load(f);v=a['vertices'];ff=a['faces'];models[k]=(v,ff)
 combined=np.vstack([v,V]);cf=np.vstack([ff,CT+len(v)])
 pm=[render(v,ff,c)[0]for c in held];cm=[render(combined,cf,c)[0]for c in held]
 pi=[iou(x,y)for x,y in zip(truePatch,pm)];ci=[iou(x,y)for x,y in zip(trueWhole,cm)]
 pt=np.linalg.norm(v[hidden]-V[hidden],axis=1)*span*1000;se=np.linalg.norm(v[seam]-V[seam],axis=1)*span*1000;angs=turns(v);ae=np.abs(angs-gtAngles);m=symmetric_surface_metrics(src,sample_surface_points(v[ff],15000,42),Hnorm)
 pairs=exact(combined,cf,np.r_[np.ones(len(ff),bool),np.zeros(len(CT),bool)]);hits=[(int(i),int(j-len(ff)))for i,j in pairs if i<len(ff)and j>=len(ff)];neighbors=sum(bool(set(map(int,ff[i]))&set(map(int,CT[j])))for i,j in hits)
 out[k]={'fit':q,'held_patch_iou_each':pi,'held_patch_iou_mean':float(np.mean(pi)),'held_patch_iou_min':min(pi),'held_attached_iou_each':ci,'held_attached_iou_mean':float(np.mean(ci)),'held_attached_iou_min':min(ci),'actual_true_surface_normalized':m,'actual_true_surface_RMS_mm':float(m['sym_rms_over_H']*S['actual_source_extent_m']*1000),'fixed_24_unobserved_patch_node_RMS_mm':float(np.sqrt(np.mean(pt**2))),'fixed_24_unobserved_patch_node_errors_mm':pt.tolist(),'actual_seam_gap_all7_nodes_mm':se.tolist(),'seam_all7_gap_RMS_mm':float(np.sqrt(np.mean(se**2))),'held_seam_col2_4_gap_RMS_mm':float(np.sqrt(np.mean(se[hc]**2))),'actual_candidate_to_context_turn_angles_deg':angs.tolist(),'seam_all7_turn_angle_MAE_deg':float(ae.mean()),'held_seam_col2_4_turn_angle_MAE_deg':float(ae[hc].mean()),'attached_strict_context_cross_pairs':len(hits),'seam_adjacent_source_grid_identity_pairs':int(neighbors),'nonseam_context_cross_pairs':len(hits)-neighbors}
a,b=out['A'],out['B'];gates={'both_standalone_physically_valid':a['fit']['valid']and b['fit']['valid'],'held_seam_gap_RMS_reduction_20pct':b['held_seam_col2_4_gap_RMS_mm']<=.8*a['held_seam_col2_4_gap_RMS_mm'],'held_true_seam_turn_error_reduction_20pct':b['held_seam_col2_4_turn_angle_MAE_deg']<=.8*a['held_seam_col2_4_turn_angle_MAE_deg'],'held_attached_mask_noninferior_02':b['held_attached_iou_mean']>=a['held_attached_iou_mean']-.02,'attached_context_strict_crossings_no_worse':b['attached_strict_context_cross_pairs']<=a['attached_strict_context_cross_pairs']}
summary={'schema':'Q9-e22-actual-collar-seam-weighted-objective','source_map_sha256':sha(P/'source-map.json'),'source':S,'fit_index_sha256':sha(Q/'fit-index.json'),'observation_admission_sha256':R['admission_sha256'],'held_patch_node_count':24,'held_seam_cols':[2,4],'actual_native_turn_angles_deg':gtAngles.tolist(),'all_arms':out,'primary_gates':gates,'primary_pass':all(gates.values()),'context_fixed_not_welded_or_snapped':True}
(O/'result.json').write_text(json.dumps(summary,indent=2,sort_keys=True,allow_nan=False)+'\n')
# Actual full native and candidate+fixed native context rendered in same views.
ss=270;gap=10;W=4*(ss+gap)+gap;Y=65+3*(ss+29)+248;im=Image.new('RGB',(W,Y),'#f5f3ee');dd=ImageDraw.Draw(im);font='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';f0=ImageFont.truetype(font,21);sm=ImageFont.truetype(font,15)
dd.text((gap,7),'Actual V-neck flank + fixed neighboring cloth: uniform vs explicit seam objective',font=f0,fill='#263d52');dd.text((gap,36),'Same 72T target, 24T untouched native context, 16 coefficients. Two observed/two held views.',font=sm,fill='#263d52')
vis=[cam['train_cameras'][0],cam['train_cameras'][1],held[2],held[8]]
for j,k in enumerate(('Native','A','B')):
 y=64+j*(ss+29);dd.text((gap,y),{'Native':'Actual native full selected panel','A':'A uniform observed LS + fixed original context','B':'B seam bundle + fixed original context'}[k],font=sm,fill='#263d52')
 if k=='Native':v,f=V,whole
 else:
  pv,pf=models[k];v=np.vstack([pv,V]);f=np.vstack([pf,CT+len(pv)])
 for i,c in enumerate(vis):
  mask,_,hit=render(v,f,c,ss);lc=Camera([0,0,0],1,c['yaw_deg'],c['pitch_deg'],(ss,ss));pic=clay(v,f,hit,lc);pic[~mask]=255;X=gap+i*(ss+gap);im.paste(Image.fromarray(pic),(X,y+20));dd.text((X+4,y+21),f'{c["yaw_deg"]:g}/{c["pitch_deg"]:g}',font=sm,fill='#263d52')
# Actual held seam profile at col2 and4, unchanged native context row6→7, no curve alignment.
top=64+3*(ss+29);dd.text((gap,top+3),'Truly withheld seam columns 2 and 4: actual material turns, candidate gap and fixed native support',font=sm,fill='#263d52')
gt=V.reshape(9,7,3)
for j,col in enumerate((2,4)):
 n=gt[5:8,col];tan=gt[6,col+1]-gt[6,col-1];tan/=np.linalg.norm(tan);e1=n[2]-n[0];e1-=tan*(e1@tan);e1/=np.linalg.norm(e1);e2=np.cross(tan,e1);M=np.c_[e1,e2];origin=n[1];ns=(n-origin)@M*span*1000
 profiles=[((v.reshape(7,7,3)[5:7,col]-origin)@M*span*1000)for v,_ in [models['A'],models['B']]];Pall=np.concatenate([ns,*profiles]);lo=Pall.min(0);hi=Pall.max(0);X0=gap+j*(W/2);sx=440/max(hi[0]-lo[0],1);sy=145/max(hi[1]-lo[1],.5);xx=X0+20;yy=top+207
 dd.rectangle((X0+5,top+34,X0+535,yy+8),fill='white',outline='#b0b9c1');dd.text((X0+12,top+16),f'Column {col}',font=sm,fill='#263d52')
 def points(p):return [(xx+(a-lo[0])*sx,yy-(b-lo[1])*sy)for a,b in p]
 p0=points(ns);dd.line(p0,fill='#182337',width=4)
 for q,colr in zip(profiles,('#cc5c0e','#1c81ba')):
  pp=points(q);dd.line(pp,fill=colr,width=3);dd.line([pp[-1],p0[1]],fill=colr,width=1)
 for px,py in p0:dd.ellipse((px-3,py-3,px+3,py+3),fill='#182337')
 dd.text((X0+12,top+217),'Native black • A orange • B blue. Thin segment = seam gap.',font=sm,fill='#263d52')
im.save(O/'actual-comparison.jpg',quality=94,optimize=True)
print('RESULT',sha(O/'result.json'),gates,'actual native turns',gtAngles.tolist())
for k,x in out.items():print(k,x['held_seam_col2_4_gap_RMS_mm'],x['held_seam_col2_4_turn_angle_MAE_deg'],x['held_attached_iou_mean'],x['attached_strict_context_cross_pairs'],x['actual_true_surface_RMS_mm'],x['fit']['valid'])
