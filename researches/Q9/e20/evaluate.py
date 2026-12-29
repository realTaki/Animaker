"""Independent actual source, withheld nodes and view evaluation after observable fit seal."""
from pathlib import Path
import os,sys,json,hashlib
import numpy as np
from PIL import Image,ImageDraw,ImageFont
H=Path(__file__).resolve().parent;E=Path(os.environ.get('ANIMAKE_RENDER_HELPERS',H.parent/'animake-q3e11-visible-parts-62'/'frozen'));sys.path.insert(0,str(E))
from render_views import Camera,raster,clay
from hjt_eval_kit import sample_surface_points,symmetric_surface_metrics
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
D=H/'observed';Q=H/'fit';R=json.loads((Q/'fit-index.json').read_text());assert R['status']=='fit'and R['actual_no_native_geometry_read'];A=json.loads((Q/'observation-admission.json').read_text());assert A['qualified']and R['admission_sha256']==sha(Q/'observation-admission.json')
for line in (H/'observed-fit-seal.sha256').read_text().splitlines():
 h,f=line.split(None,1);assert sha(H/f)==h
P=H/'private';S=json.loads((P/'source-map.json').read_text());assert S['native_held_not_rendered']and S['actual_grid_sha256']==sha(P/'actual-native-grid.npz')
z=np.load(P/'actual-native-grid.npz',allow_pickle=False);cam=json.loads((D/'camera.json').read_text());span=cam['picture_span_m'];center=np.asarray(cam['train_cameras'][0]['target_m']);V=(z['vertices']-center)/span;F=z['faces'];Hnorm=S['actual_source_extent_m']/span
N=512;held=[Camera(center,span,y,p,(N,N)).describe() for y,p in cam['held_spec_only']]
O=H/'actual-eval';assert not O.exists();O.mkdir(mode=0o700)
def render(v,f,c,size=N):
 ax=np.asarray(c['axes_right_up_back']);q=v@ax.T;xyz=np.c_[size/2+size*q[:,0],size/2-size*q[:,1],q[:,2]];hit,_,near=raster(xyz,f,(size,size),one_sided=False);return hit>=0,near,hit
true=[render(V,F,c)[0]for c in held]
known={r*11+c for r in(0,2,3,5,6)for c in(0,2,4,6,8,10)}
hidden=np.array([k for k in range(77)if k not in known]);assert len(hidden)==47
def turns(v):
 g=v.reshape(7,11,3);t=[]
 for r in(3,5):
  for c in(1,3,5,7,9):
   a=g[r,c]-g[r-1,c];b=g[r+1,c]-g[r,c];t.append(float(np.degrees(np.arccos(np.clip(a@b/(np.linalg.norm(a)*np.linalg.norm(b)),-1,1)))))
 return np.array(t)
tone=turns(V)
src=sample_surface_points(V[F],15000,42);out={};meshes={}
for kind,q in R['arms'].items():
 f=Q/kind/'mesh.npz';assert sha(f)==q['mesh_sha256'];z=np.load(f,allow_pickle=False);v=z['vertices'];t=z['faces'];meshes[kind]=(v,t)
 pred=[render(v,t,c)[0]for c in held];v1=np.asarray(true);v2=np.asarray(pred);iou=(v1&v2).sum((1,2))/np.maximum(1,(v1|v2).sum((1,2)))
 pt=np.linalg.norm(v[hidden]-V[hidden],axis=1)*span*1000;an=turns(v);err=np.abs(an-tone);m=symmetric_surface_metrics(src,sample_surface_points(v[t],15000,42),Hnorm)
 out[kind]={'fit':q,'held_iou_each':iou.tolist(),'held_iou_mean':float(iou.mean()),'held_iou_min':float(iou.min()),'fixed_47_unobserved_node_RMS_mm':float(np.sqrt(np.mean(pt**2))),'fixed_47_unobserved_node_p95_mm':float(np.percentile(pt,95)),'actual_unobserved_node_errors_mm':pt.tolist(),'candidate_profile_turns_deg':an.tolist(),'mean_abs_crease_turn_error_deg':float(err.mean()),'actual_crease_turn_abs_errors_deg':err.tolist(),'true_surface_metrics_normalized':m,'true_surface_RMS_mm':float(m['sym_rms_over_H']*S['actual_source_extent_m']*1000)}
a,b=out['A'],out['B'];gates={'both_physical_valid':a['fit']['valid']and b['fit']['valid'],'unobserved_node_RMS_reduction_atleast10pct':b['fixed_47_unobserved_node_RMS_mm']<=.9*a['fixed_47_unobserved_node_RMS_mm'],'crease_turn_error_reduction_atleast10pct':b['mean_abs_crease_turn_error_deg']<=.9*a['mean_abs_crease_turn_error_deg'],'held_mean_IoU_noninferior_02':b['held_iou_mean']>=a['held_iou_mean']-.02}
summary={'schema':'Q9-e20-native-hem-fold-basis','source_map_sha256':sha(P/'source-map.json'),'source':S,'fit_index_sha256':sha(Q/'fit-index.json'),'admission_sha256':R['admission_sha256'],'actual_qualified_visible_marks':A['qualified_marks'],'held_material_node_count':47,'held_node_ids':hidden.tolist(),'held_profile_turn_rows':[3,5],'held_profile_turn_columns':[1,3,5,7,9],'actual_source_crease_turn_deg':tone.tolist(),'all_arms':out,'primary_gates':gates,'primary_pass':all(gates.values()),'actual_fixed_UV_labels_source_assisted':True}
(O/'result.json').write_text(json.dumps(summary,indent=2,sort_keys=True,allow_nan=False)+'\n')
# Actual two training and two held render comparison, plus genuine source and estimated held profiles.
ss=280;gap=10;W=4*(ss+gap)+gap;Y=69+3*(ss+29)+240;im=Image.new('RGB',(W,Y),'#f5f3ee');dr=ImageDraw.Draw(im);font='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';f0=ImageFont.truetype(font,22);sm=ImageFont.truetype(font,15);dr.text((gap,8),'Actual native hem fold: smooth quartic versus two-crease basis',font=f0,fill='#263d52');dr.text((gap,39),'Equal 120 triangles and 20 vector coefficients. First two observed, last two independent held cameras.',font=sm,fill='#263d52')
vv=[cam['train_cameras'][0],cam['train_cameras'][1],held[2],held[8]]
for j,(label0,P,T)in enumerate([('Native actual local garment hem',V,F),('A smooth profile',*meshes['A']),('B two-crease profile',*meshes['B'])]):
 y=65+j*(ss+29);dr.text((gap,y),label0,font=sm,fill='#263d52')
 for k,c in enumerate(vv):
  m,_,hit=render(P,T,c,ss);lc=Camera([0,0,0],1,c['yaw_deg'],c['pitch_deg'],(ss,ss));pic=clay(P,T,hit,lc);pic[~m]=255;x=gap+k*(ss+gap);im.paste(Image.fromarray(pic),(x,y+20));dr.text((x+4,y+21),f'{c["yaw_deg"]:g}/{c["pitch_deg"]:g}',font=sm,fill='#263d52')
# Plot coordinate profiles of actual unseen column 5 (long edges, physical mm).
top=65+3*(ss+29);dr.text((gap,top+3),'Unobserved central material column 5: actual y–z section; rows 3 and 5 are crease labels',font=sm,fill='#263d52')
profiles=[V.reshape(7,11,3)[:,5,1:3]*span*1000,meshes['A'][0].reshape(7,11,3)[:,5,1:3]*span*1000,meshes['B'][0].reshape(7,11,3)[:,5,1:3]*span*1000]
allp=np.concatenate(profiles);lo=allp.min(0);hi=allp.max(0);sx=650/max((hi-lo)[0],1);sy=160/max((hi-lo)[1],1);x0=65;y0=top+200;dr.rectangle((x0-10,top+30,x0+665,y0+8),fill='white',outline='#b0b9c1')
for label0,p,col in zip(('Actual native','A smooth','B crease'),profiles,('#182337','#cc5c0e','#1c81ba')):
 pts=[(x0+(u-lo[0])*sx,y0-(v-lo[1])*sy) for u,v in p];dr.line(pts,fill=col,width=3)
 for j,(x,y)in enumerate(pts):dr.ellipse((x-3,y-3,x+3,y+3),fill=col)
for j,(label0,col)in enumerate(zip(('Actual native','A smooth','B crease'),('#182337','#cc5c0e','#1c81ba'))):
 y=top+50+j*34;dr.line((760,y,790,y),fill=col,width=4);dr.text((800,y-8),label0,font=sm,fill='#263d52')
dr.text((x0,top+208),'Physical y (mm), horizontal; z (mm), vertical (expanded). No curve re-alignment.',font=sm,fill='#263d52')
im.save(O/'actual-comparison.jpg',quality=94,optimize=True)
print('RESULT',sha(O/'result.json'),'gates',gates)
for k,x in out.items():print(k,'unobserved RMS',x['fixed_47_unobserved_node_RMS_mm'],'crease error',x['mean_abs_crease_turn_error_deg'],'held',x['held_iou_mean'],'surface RMS',x['true_surface_RMS_mm'],'valid',x['fit']['valid'])
