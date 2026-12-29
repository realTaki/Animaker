from pathlib import Path
import os
import sys,json,time,hashlib
import numpy as np
from scipy.spatial import ConvexHull
from scipy.ndimage import distance_transform_edt
from PIL import Image,ImageDraw,ImageFont
R=Path(os.environ['ANIMAKE_REPO']).resolve();sys.path.insert(0,str(R/'base/qa'));from render_views import Camera,raster,clay;from posed_glb import PosedGLB;from strict_crossing_gate import exact
from surface_metrics import geometry_top,strict,surface
from skeleton import skeleton
D=Path(__file__).resolve().parent;PRE=Path(os.environ['ANIMAKE_RETURN_PRIVATE_QUALIFICATION']).resolve();SRC=Path(os.environ['ANIMAKE_CARLOTTA_PRIVATE_NATIVE_NPZ']).resolve();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();begin=time.monotonic()
for l in (D/'candidate-freeze.sha256').read_text().splitlines():h,p=l.split('  ',1);assert sha(D/p)==h
q=json.load(open(PRE/'qualification.json'));cfg=q['source_cam'];S=cfg['S'];C=cfg['center_m'];span=cfg['span_m'];z=np.load(SRC);source=(z['p19_2'],z['f19_2']);models={'source':source};guides={}
for k in 'AB':
 a=np.load(D/f'candidate-private/{k}.npz');p=list(PosedGLB(D/f'candidate-private/{k}.glb').parts())[0];assert np.array_equal(p.points,a['P'].astype('f4'))and np.array_equal(p.triangles,a['F']);models[k]=(p.points,p.triangles);guides[k]=a['conditional_centerline']
ctx={f'h{i}':(z[f'p19_{i}'],z[f'f19_{i}'])for i in range(1,9)if i!=2};ctx.update({f'm{i}':(z[f'p{i}'],z[f'f{i}'])for i in [0,1,7,8,20,22,23,24,25,26,27,28,29,30]})
def phys(p,f):
 co={}
 for k,(v,g)in ctx.items():
  a=strict(p,f,v,g)
  if len(a):co[k]=len(a)
 return {'native_topology':geometry_top(p,f),'self_strict':len(exact(p,f,np.ones(len(f),bool))),'external_strict':sum(co.values()),'external_families':co}
physical={k:phys(*m)for k,m in models.items()};pp=[];ff=[];off=0
for p,f in ctx.values():pp.append(p);ff.append(f+off);off+=len(p)
CP=np.vstack(pp);CF=np.vstack(ff)
def iou(a,b):
 d=(a|b).sum();return float((a&b).sum()/d)if d else None
def distance_to_poly(q,path):
 a=path[:-1];b=path[1:];v=b-a;u=q[:,None,:]-a[None,:,:];den=np.sum(v*v,axis=1);t=np.clip(np.einsum('nki,ki->nk',u,v)/np.maximum(den,1e-30),0,1);return np.sqrt(np.sum((u-t[:,:,None]*v[None])**2,axis=2).min(1))
def pathscore(a,b):
 return float(np.sqrt(np.mean(np.r_[distance_to_poly(a,b),distance_to_poly(b,a)]**2)))
results={'source_sha256':q['source_sha256'],'candidate_freeze_sha256':sha(D/'candidate-freeze.sha256'),'source_physical':physical['source'],'actual_held_source_path_qualification':[],'arms':{}}
views=[(157.5,0),(135,0),(112.5,0),(225,0),(135,20),(112.5,-20)];rows={k:[]for k in 'AB'};H=D/'held-private';H.mkdir(exist_ok=True);board=Image.new('RGB',(3*340,6*355+76),(246,243,237));g=ImageDraw.Draw(board);ft=lambda s:ImageFont.load_default(size=s);g.text((8,6),'PRIVATE actual source return curl | six new held views',font=ft(22),fill='#263a4d');g.text((8,37),'Source / A equal arc / B branch epipolar alignment; actual native clay, conditional guide shown',font=ft(14),fill='#263a4d')
for j,(yaw,pitch)in enumerate(views):
 c=Camera(C,span,yaw,pitch,size=(S,S));h0,_,d0=raster(c(source[0]),source[1],c.size,False);s0=h0>=0;hr,_,dr=raster(c(CP),CF,c.size,False);vis0=s0&(d0>dr);yy,xx=np.where(s0);pts=np.c_[xx,yy];hull=ConvexHull(pts);mask=Image.new('1',(S,S));dd=ImageDraw.Draw(mask);dd.polygon([tuple(v)for v in pts[hull.vertices]],fill=1);hm=np.asarray(mask,bool);gap=hm&~s0&(distance_transform_edt(~s0)>2)&(distance_transform_edt(hm)>2)
 sourcepath=None
 try:
  p,sk,b,rec=skeleton(s0);valid=rec['largest_8connected_fraction']>=.99 and rec['skeleton_endpoints']==2 and rec['principal_path_fraction']>=.8 and rec['root_y_minus_tip_y_px']>=10
  if valid:sourcepath=p
  record={'yaw':yaw,'pitch':pitch,'actual_source_path_qualified':bool(valid),**rec}
 except Exception as e:record={'yaw':yaw,'pitch':pitch,'actual_source_path_qualified':False,'reason':str(e)}
 results['actual_held_source_path_qualification'].append(record)
 for i,(k,(P,F))in enumerate(models.items()):
  h,_,dep=raster(c(P),F,c.size,False);iso=h>=0;vis=iso&(dep>dr);im=Image.fromarray(clay(P,F,h,c));dd=ImageDraw.Draw(im)
  if k=='source' and sourcepath is not None:dd.line([tuple(t)for t in sourcepath],fill='#efa05c',width=2)
  if k!='source':
   p=c(guides[k])[:,:2];dd.line([tuple(t)for t in p],fill='#ef9455',width=2);xx=np.floor(p[:,0]).astype(int);yy=np.floor(p[:,1]).astype(int);ok=(xx>=0)&(xx<S)&(yy>=0)&(yy<S);hit=np.zeros(len(p),bool);hit[ok]=s0[yy[ok],xx[ok]]
   rows[k].append({'yaw':yaw,'pitch':pitch,'isolated_IoU':iou(iso,s0),'visible_context_IoU':iou(vis,vis0),'source_gap_pixels':int(gap.sum()),'source_gap_preserved':float((gap&~iso).sum()/gap.sum())if gap.any()else None,'source_held_path_qualified':bool(sourcepath is not None),'held_observation_centerline_RMS_px':pathscore(p,sourcepath)if sourcepath is not None else None,'held_root_error_px':float(np.linalg.norm(p[0]-sourcepath[0]))if sourcepath is not None else None,'held_tip_error_px':float(np.linalg.norm(p[-1]-sourcepath[-1]))if sourcepath is not None else None,'projected_guide_inside_actual_source_mask_fraction':float(hit.mean())})
  im.save(H/f'{j}-{k}-actual.png');im.thumbnail((330,330));board.paste(im,(i*340+5,j*355+75));g.text((i*340+8,j*355+58),f'{k} yaw{yaw}° pitch{pitch:+}°',font=ft(13),fill='#263a4d')
board.save(D/'private-held-board.jpg',quality=92)
def avg(v):a=[x for x in v if x is not None];return float(np.mean(a))if a else None
for k in 'AB':
 row=rows[k];a={'mean_isolated_IoU':avg([x['isolated_IoU']for x in row]),'worst_isolated_IoU':min(x['isolated_IoU']for x in row),'mean_context_visible_IoU':avg([x['visible_context_IoU']for x in row]),'mean_source_gap_preserved':avg([x['source_gap_preserved']for x in row]),'actual_held_centerline_paths':sum(x['source_held_path_qualified']for x in row),'mean_actual_held_centerline_RMS_px':avg([x['held_observation_centerline_RMS_px']for x in row]),'mean_root_projection_error_px':avg([x['held_root_error_px']for x in row]),'mean_tip_projection_error_px':avg([x['held_tip_error_px']for x in row]),'mean_guide_in_actual_source_mask':avg([x['projected_guide_inside_actual_source_mask_fraction']for x in row])};sf=surface(source,models[k],2129);f=physical[k];top=f['native_topology'];novel=sorted(set(f['external_families'])-set(physical['source']['external_families']));f['new_source_families']=novel
 g0={'native_closed_positive_self_zero':top['T']==240 and top['V']==122 and top['Euler']==2 and top['signed_volume_mm3']>0 and not any(top[n]for n in ['boundary','nonmanifold','bad_winding','degenerate'])and f['self_strict']==0,'actual_held_isolated_shape':a['mean_isolated_IoU']>=.80 and a['worst_isolated_IoU']>=.70,'actual_source_negative_space':a['mean_source_gap_preserved']is not None and a['mean_source_gap_preserved']>=.90,'actual_held_centerline_observation':a['actual_held_centerline_paths']>=4 and a['mean_actual_held_centerline_RMS_px']<=5 and a['mean_root_projection_error_px']<=10 and a['mean_tip_projection_error_px']<=10,'actual_native_RMS':sf['source_to_candidate_RMS_mm']<=2,'source_relative_external_no_new':not novel and f['external_strict']<=physical['source']['external_strict']}
 results['arms'][k]={'aggregate':a,'held':row,'actual_native_surface':sf,'physical':f,'build':json.load(open(D/f'{k}-build.json')),'actual_native_GLTF_readback_exact':True,'absolute':{'criteria':g0,'passed':int(sum(g0.values())),'total':len(g0),'all_pass':all(g0.values())}}
A,B=[results['arms'][k]for k in 'AB'];a,b=(r['aggregate']for r in [A,B]);ap,bp=(r['physical']for r in [A,B]);sa,sb=(r['actual_native_surface']for r in [A,B]);g={'held_centerline_observation_gain15pct':a['mean_actual_held_centerline_RMS_px'] is not None and b['mean_actual_held_centerline_RMS_px']is not None and b['mean_actual_held_centerline_RMS_px']<=.85*a['mean_actual_held_centerline_RMS_px'],'held_surface_no_regression_over2pp':b['mean_isolated_IoU']>=a['mean_isolated_IoU']-.02,'actual_native_RMS_noninferiority':sb['source_to_candidate_RMS_mm']<=sa['source_to_candidate_RMS_mm']+.5,'actual_gap_noninferiority':b['mean_source_gap_preserved']>=a['mean_source_gap_preserved']-.02,'actual_contact_noninferiority':bp['external_strict']<=ap['external_strict'] and not(set(bp['external_families'])-set(ap['external_families'])),'B_all_absolute':B['absolute']['all_pass']}
results['comparison']={'criteria':g,'passed':int(sum(g.values())),'total':len(g),'all_pass':all(g.values())};results['evaluation_wall_seconds']=time.monotonic()-begin;(D/'result.json').write_text(json.dumps(results,indent=2,allow_nan=False));print('SOURCE',physical['source']);print('A',a,sa,ap,A['absolute']);print('B',b,sb,bp,B['absolute']);print(results['comparison'],results['evaluation_wall_seconds'])
