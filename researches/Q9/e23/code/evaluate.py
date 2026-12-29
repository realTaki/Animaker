from pathlib import Path
import os
import sys,json,time,io,hashlib,math
import numpy as np
from scipy.ndimage import binary_erosion,distance_transform_edt
from PIL import Image,ImageDraw,ImageFont
R=Path(os.environ['ANIMAKE_REPO']).resolve();sys.path.insert(0,str(R/'base/qa'));from posed_glb import PosedGLB
from render_views import Camera,raster,clay
from strict_crossing_gate import exact,cross_exact
from surface_metrics import geometry_top,strict,surface,near
D=Path(__file__).resolve().parent;PRE=Path(os.environ['ANIMAKE_LOD_PRIVATE_QUALIFICATION']).resolve();SOURCE=Path(os.environ['ANIMAKE_AKANE_VRM']).resolve();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();assert sha(SOURCE)=='68e1b0b1393af9010762dcea2aaa037a92cc4bb6e1c501b8929e45aa99db4409'
for l in (D/'candidate-freeze.sha256').read_text().splitlines():h,p=l.split('  ',1);assert sha(D/p)==h
start=time.monotonic();q=np.load(PRE/'private-native-hair.npz');sal=np.load(PRE/'private-features.npz');cam=json.load(open(PRE/'feature-qualification.json'))['camera'];ctr=cam['center_m'];span=cam['span_m'];S=cam['size'];labels=q['physical_label'];sourceF=q['F'];srcraw=q['source_raw_index'];ns=len(sourceF);src=PosedGLB(SOURCE);g={k:PosedGLB(D/f'candidate-private/{k}-native.glb')for k in 'AB'};maps={k:np.load(D/f'candidate-private/{k}-native-map.npz')for k in 'AB'};sels={k:np.load(D/f'candidate-private/{k}-selection.npz')for k in 'AB'}
roots=src.doc['extensions']['VRM']['secondaryAnimation']['boneGroups'][0]['bones'];names=[src.nodes[i]['name']for i in roots];assert len(names)==8
def rz(a):a=np.radians(a);return np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1]])
states={'rest':{},'spring_control_plus':{x:rz(8*(-1)**i)for i,x in enumerate(names)},'spring_control_minus':{x:rz(-8*(-1)**i)for i,x in enumerate(names)}}
yaws=[(v,0)for v in [22.5,67.5,112.5,157.5,202.5,247.5,292.5,337.5]]+[(135,18),(225,-18)]
# Actual original hair atlas data. CPU projected bilinear UV color uses real original UV, not shader lighting.
pbr=src.doc['materials'][1]['pbrMetallicRoughness'];t0=pbr['baseColorTexture'];tf=t0.get('extensions',{}).get('KHR_texture_transform',{});assert tf.get('offset',[0,0])==[0,0]and tf.get('scale',[1,1])==[1,1];tex=src.doc['textures'][t0['index']];im=src.doc['images'][tex['source']];bv=src.doc['bufferViews'][im['bufferView']];o=bv.get('byteOffset',0);atlas=np.asarray(Image.open(io.BytesIO(bytes(src.file.bin[o:o+bv['byteLength']]))).convert('RGB'),float);H,W=atlas.shape[:2];factor=np.array(pbr.get('baseColorFactor',[1,1,1,1]))[:3];print('actual atlas',atlas.shape,flush=True)
def bilinear(uv):
 x=np.clip(uv[:,0]*W-.5,0,W-1);y=np.clip(uv[:,1]*H-.5,0,H-1);x0=x.astype(int);y0=y.astype(int);x1=np.minimum(x0+1,W-1);y1=np.minimum(y0+1,H-1);a=x-x0;b=y-y0;v=(atlas[y0,x0]*(1-a)[:,None]*(1-b)[:,None]+atlas[y0,x1]*a[:,None]*(1-b)[:,None]+atlas[y1,x0]*(1-a)[:,None]*b[:,None]+atlas[y1,x1]*a[:,None]*b[:,None])*factor
 return v
def weld(P,F):
 uu,rv=np.unique(P,axis=0,return_inverse=True);return uu,rv[F]
def source_top(P,F):
 raw=geometry_top(P,F);v,f=weld(P,F);w=geometry_top(v,f);return {'raw':raw,'welded':w}
def keep_top(a,b):
 return all(a[t][j]==b[t][j]for t in ['raw','welded']for j in ['Euler','boundary','nonmanifold','bad_winding','degenerate'])
def compact(P,F):
 u,rv=np.unique(F,return_inverse=True);return P[u],rv.reshape(-1,3)
def context(parts,lo,hi):
 P=[];F=[];id=[];off=0
 for p in parts:
  if p.name=='Body/1':continue
  ff=p.triangles;z=p.points[ff];mask=((z.max(1)>=lo)&(z.min(1)<=hi)).all(1);ids=np.flatnonzero(mask)
  if not len(ids):continue
  v,g=compact(p.points,ff[ids]);v,g=weld(v,g);P.append(v);F.append(g+off);off+=len(v);id.extend([(p.name,int(i))for i in ids])
 return np.vstack(P),np.vstack(F),id
def crossings(P,F,ids,lab,ctx):
 pp,ff=weld(P,F);j=exact(pp,ff,np.ones(len(ff),bool));inner=set();inter=set()
 for a,b in j:
  z=tuple(sorted((int(ids[a]),int(ids[b]))));(inner if lab[a]==lab[b]else inter).add(z)
 cp,cf,ci=ctx;aa=strict(pp,ff,cp,cf);outer={(int(ids[a]),ci[b][0],ci[b][1])for a,b in aa}
 return {'self':inner,'intermass':inter,'external':outer}
def render(c,P,F,U,lab,C):
 a,_,_=raster(c(P),F,c.size,False);isol=a>=0
 pp,ff,_=C;v=np.vstack([P,pp]);faces=np.vstack([F,ff+len(P)]);h,b,_=raster(c(v),faces,c.size,False);good=(h>=0)&(h<len(F));owner=np.zeros(h.shape,int);owner[good]=lab[h[good]];px=np.zeros(h.shape+(3,),float)
 uv=np.einsum('nij,ni->nj',U[F[h[good]]],b[good]);px[good]=bilinear(uv)
 return isol,owner,px,clay(v,faces,h,c)
def iou(a,b):
 d=(a|b).sum();return float((a&b).sum()/d)if d else None
def edges(a,b):
 aa=a&~binary_erosion(a);bb=b&~binary_erosion(b)
 if not aa.any() or not bb.any():return np.array([2*S],float)
 return np.r_[distance_transform_edt(~bb)[aa],distance_transform_edt(~aa)[bb]]
def stats(v):a=np.asarray(v,float);return {'rms':float(np.sqrt(np.mean(a*a))) if len(a)else None,'max':float(a.max())if len(a)else None,'n':len(a)}
HOLD=D/'held-private';HOLD.mkdir(exist_ok=True)
# Native source and reduction lineage are immutable. Raw candidate source ids refer to exact decoder source vertices.
res={'source_model_sha256':sha(SOURCE),'candidate_freeze_sha256':sha(D/'candidate-freeze.sha256'),'actual_native_source_spring_names':names,'original_native_animation_clips':len(src.doc.get('animations',[])),'actual_control_degree':8,'camera_held':yaws,'source_topology':None,'source_per_state':{},'arms':{k:{'poses':{},'native_pose_readback':{},'held_rows':[],'source_contacts':{},'native_topology':{},'surface':{},'feature':{}}for k in 'AB'}}
contactsave={};edge_all={k:[]for k in 'AB'};feature_all={k:{n:[]for n in ['outer','layer','root','tip','seam']}for k in 'AB'}
for state,turn in states.items():
 ts=time.monotonic();parts=src.parts(turn=turn);srcpart=next(p for p in parts if p.name=='Body/1');P0=srcpart.points[srcraw];F0=sourceF;C=context(parts,P0.min(0)-.015,P0.max(0)+.015);orig={'P':P0,'F':F0,'U':q['U'],'ids':np.arange(ns),'lab':labels}
 if state=='rest':res['source_topology']=source_top(P0,F0)
 models={'source':orig};contactsave[state]={}
 for k in 'AB':
  parts2=g[k].parts(turn=turn);p2=next(p for p in parts2 if p.name=='Body/1');mp=maps[k];s=mp['survivor_raw_local'];f=mp['compact_F'];ids=mp['source_face_ids'];assert np.array_equal(p2.triangles,f);expected=P0[s];px=np.max(abs(p2.points-expected));exact_p=bool(np.array_equal(p2.points,expected));other=all(np.array_equal(a.points,b.points)and np.array_equal(a.triangles,b.triangles)for a,b in zip(parts,parts2)if a.name!='Body/1');assert other
  res['arms'][k]['native_pose_readback'][state]={'exact_survivor_pose_P':exact_p,'max_abs_delta_m':float(px),'all_other_actual_source_parts_exact':other}
  models[k]={'P':p2.points,'F':f,'U':q['U'][s],'ids':ids,'lab':labels[ids]}
  top=source_top(p2.points,f);res['arms'][k]['native_topology'][state]=top
 src_cross=crossings(P0,F0,np.arange(ns),labels,C);contactsave[state]['source']={k:sorted(v)for k,v in src_cross.items()};res['source_per_state'][state]={'contacts':{k:len(v)for k,v in src_cross.items()},'fixed_context_T':len(C[1])};print('state',state,'source contact',res['source_per_state'][state],flush=True)
 for k in 'AB':
  a=models[k];cross=crossings(a['P'],a['F'],a['ids'],a['lab'],C);contactsave[state][k]={n:sorted(v)for n,v in cross.items()};rc={n:{'raw':len(v),'source_retained':len(v&src_cross[n]),'new_source_ids':len(v-src_cross[n]),'removed_source_ids':len(src_cross[n]-v)}for n,v in cross.items()};res['arms'][k]['source_contacts'][state]=rc
  per={};ff={n:[]for n in feature_all[k]};fs=sels[k];locks=fs['common_lock'];s0=sal
  for i in range(1,24):
   mf=F0[labels==i];cf=a['F'][a['lab']==i];p,f=compact(P0,mf);v,fface=compact(a['P'],cf);per[str(i)]=surface((p,f),(v,fface),1800+i)
   ids=np.unique(mf);_,uv=np.unique(q['original_P'][ids],axis=0,return_index=True);ids=ids[uv];dd,_=near(P0[ids],np.zeros((len(ids),3)),v,fface)
   flags={'outer':s0['outer'][ids]>0,'layer':s0['layer'][ids]>0,'root':s0['root'][ids],'tip':s0['tip'][ids],'seam':q['raw_lock'][ids]}
   for n,b0 in flags.items():ff[n].extend(dd[b0].tolist());feature_all[k][n].extend(dd[b0].tolist())
  res['arms'][k]['surface'][state]=per;res['arms'][k]['feature'][state]={n:stats(v)for n,v in ff.items()};print(state,k,'contacts',{n:(p['raw'],p['new_source_ids'])for n,p in rc.items()},'per mass RMS macro',np.mean([v['bidirectional_RMS_mm']for v in per.values()]),flush=True)
 for j,(yaw,pitch)in enumerate(yaws):
  c=Camera(ctr,span,yaw,pitch,size=(S,S));out={k:render(c,v['P'],v['F'],v['U'],v['lab'],C)for k,v in models.items()};is0,own0,tex0,im0=out['source']; 
  for k in 'AB':
   iso,own,tex,im=out[k];ed=edges(iso,is0);edge_all[k].extend(ed.tolist());mac=[iou(own==i,own0==i)for i in range(1,24)];mac=[v for v in mac if v is not None];ov=(own>0)&(own0>0);uvmae=float(np.abs(tex[ov]-tex0[ov]).mean()/255)if ov.any()else None
   res['arms'][k]['held_rows'].append({'state':state,'yaw':yaw,'pitch':pitch,'isolated_hair_IoU':iou(iso,is0),'visible_hair_IoU':iou(own>0,own0>0),'visible_mass_macro_IoU':float(np.mean(mac)),'symmetric_isolated_contour_mean_px':float(ed.mean()),'symmetric_isolated_contour_p95_px':float(np.percentile(ed,95)),'visible_both_UV_atlas_RGB_MAE':uvmae,'visible_both_hair_px':int(ov.sum())})
  if (state=='rest'and j in [0,3,8])or(state=='spring_control_plus'and j==6)or(state=='spring_control_minus'and j==5):
   for k,(iso,own,tx,im)in out.items():
    col=im.copy();vis=own>0;col[vis]=tx[vis].astype('u1')
    Image.fromarray(col).save(HOLD/f'{state}-{j}-{k}-actual-atlas.png');Image.fromarray(im).save(HOLD/f'{state}-{j}-{k}-clay.png')
 print('state wall',state,time.monotonic()-ts,flush=True)
(D/'private-contact-pairs.json').write_text(json.dumps(contactsave))
for k in 'AB':
 a=res['arms'][k];h=a['held_rows'];surf=[z for v in a['surface'].values()for z in v.values()];feat={n:stats(v)for n,v in feature_all[k].items()};topgood=all(keep_top(source_top(q['P'],q['F']),a['native_topology'][n])for n in states) # source topology stable by exact native source topology; source actual controls do not degenerate.
 # Source invariant exact topology at rest plus same native source skin deformation; root/locked/ears export exact. Native source/candidate pose exact separately.
 agg={'mean_isolated_IoU':float(np.mean([v['isolated_hair_IoU']for v in h])),'worst_isolated_IoU':min(v['isolated_hair_IoU']for v in h),'mean_visible_IoU':float(np.mean([v['visible_hair_IoU']for v in h])),'mean_visible_mass_macro_IoU':float(np.mean([v['visible_mass_macro_IoU']for v in h])),'mean_symmetric_contour_px':float(np.mean([v['symmetric_isolated_contour_mean_px']for v in h])),'pooled_symmetric_contour_p95_px':float(np.percentile(edge_all[k],95)),'mean_visible_UV_RGB_MAE':float(np.mean([v['visible_both_UV_atlas_RGB_MAE']for v in h if v['visible_both_UV_atlas_RGB_MAE'] is not None])),'mean_mass_bidir_RMS_mm':float(np.mean([v['bidirectional_RMS_mm']for v in surf])),'worst_mass_bidir_RMS_mm':max(v['bidirectional_RMS_mm']for v in surf),'all_feature_points':feat,'outer_layer_feature_RMS_mm':stats(feature_all[k]['outer']+feature_all[k]['layer'])['rms'],'new_source_contact_ids_total':sum(v['new_source_ids']for r in a['source_contacts'].values()for v in r.values())};a['aggregate']=agg
 native=all(z['exact_survivor_pose_P']and z['all_other_actual_source_parts_exact']for z in a['native_pose_readback'].values());er=json.load(open(D/'export-receipt.json'))[k];g={'exact_budget_protected_ears':er['native_actual_T']==8001 and int(np.isin(labels[sels[k]['source_face_ids']],[6,7]).sum())==1056,'source_native_attrs_pose_and_topology':bool(native and topgood and er['all_survivor_raw_attributes_exact']and er['all_nonhair_original_primitives_material_skin_nodes_vrm_extensions_exact']and er['all_zero_morph_channels_exact']),'held_geometry_and_visible_owner':agg['mean_isolated_IoU']>=.98 and agg['worst_isolated_IoU']>=.95 and agg['mean_visible_mass_macro_IoU']>=.90,'held_contour':agg['mean_symmetric_contour_px']<=2 and agg['pooled_symmetric_contour_p95_px']<=4,'native_surface_RMS':agg['mean_mass_bidir_RMS_mm']<=2 and agg['worst_mass_bidir_RMS_mm']<=5,'actual_root_seam_tip':feat['root']['rms']<=1e-6 and feat['seam']['rms']<=1e-6 and feat['tip']['rms']<=2,'no_new_actual_source_pairs_any_state':agg['new_source_contact_ids_total']==0};a['absolute_gates']={'criteria':g,'passed':int(sum(g.values())),'total':len(g),'all_pass':all(g.values())}
A,B=(res['arms'][k]for k in 'AB');a,b=(u['aggregate']for u in [A,B]);new_less=all(B['source_contacts'][s][n]['new_source_ids']<=A['source_contacts'][s][n]['new_source_ids']for s in states for n in ['self','intermass','external']);g={'native_RMS_10pct_or_actual_feature_15pct':b['mean_mass_bidir_RMS_mm']<=.9*a['mean_mass_bidir_RMS_mm'] or b['outer_layer_feature_RMS_mm']<=.85*a['outer_layer_feature_RMS_mm'],'no_mean_mask_or_visible_owner_regression':b['mean_isolated_IoU']>=a['mean_isolated_IoU']-.002 and b['mean_visible_mass_macro_IoU']>=a['mean_visible_mass_macro_IoU']-.01,'no_contour_regression_over_point25px':b['mean_symmetric_contour_px']<=a['mean_symmetric_contour_px']+.25,'no_worst_or_tip_RMS_regression_over_point5mm':b['worst_mass_bidir_RMS_mm']<=a['worst_mass_bidir_RMS_mm']+.5 and b['all_feature_points']['tip']['rms']<=a['all_feature_points']['tip']['rms']+.5,'no_additional_novel_source_contact_count':new_less,'B_absolute_all':B['absolute_gates']['all_pass']};res['comparison']={'criteria':g,'passed':int(sum(g.values())),'total':len(g),'all_pass':all(g.values())};res['held_wall_seconds']=time.monotonic()-start;(D/'result.json').write_text(json.dumps(res,indent=2,allow_nan=False));print('A',a,A['absolute_gates']);print('B',b,B['absolute_gates']);print(res['comparison'],'total seconds',res['held_wall_seconds'])
