from pathlib import Path
import sys,time,json
import numpy as np
from scipy.ndimage import binary_erosion,distance_transform_edt
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parent;from source import Camera,load,observe,sha,R,raster,clay
from posed_glb import PosedGLB
from strict_crossing_gate import exact
from surface_metrics import geometry_top,strict,surface
start=time.monotonic()
for l in (D/'candidate-freeze.sha256').read_text().splitlines():h,p=l.split('  ',1);assert sha(D/p)==h
data,target,truth,ctx=load();assert set(truth)=={78};q=json.load(open(D/'train/packet.json'));cfg=q['camera'];S=cfg['size'];models={'source':truth[78]}
for k in 'AB':
 m=PosedGLB(D/f'candidate-private/{k}.glb');a=np.load(D/f'candidate-private/{k}.npz');p=list(m.parts());assert len(p)==1 and np.array_equal(p[0].points,a['P78'].astype('f4')) and np.array_equal(p[0].triangles,a['F']);models[k]=(p[0].points,p[0].triangles)
def physical(g):
 p,f=g;top=geometry_top(p,f);out={};fixedpairs=set()
 for k,(v,h) in ctx.items():
  a=strict(p,f,v,h)
  if k=='h17:76':fixedpairs=set(map(tuple,a.tolist()))
  elif len(a):out[k]=len(a)
 t=p[f];areas=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)*.5*1e6
 return {'topology':top,'self':len(exact(p,f,np.ones(len(f),bool))),'fixed76_pairs':len(fixedpairs),'external_other_pairs':sum(out.values()),'external_other_families':out,'min_area_mm2':float(areas.min())},fixedpairs
ph={};pairs={}
for k,g in models.items():ph[k],pairs[k]=physical(g)
assert ph['source']['fixed76_pairs']==0
def iou(a,b):
 d=(a|b).sum();return float((a&b).sum()/d)if d else None
def dist(a,b,roi):
 aa=(a&~binary_erosion(a))&roi;bb=(b&~binary_erosion(b))&roi
 if not aa.any() and not bb.any():return None
 if not aa.any()or not bb.any():return float(2*S)
 return float((distance_transform_edt(~bb)[aa].mean()+distance_transform_edt(~aa)[bb].mean())/2)
def pred(c,v,g):
 P,F=g;hit,_,dep=raster(c(P),F,c.size,False);iso=hit>=0;own=(dep>v['fixed_depth']+1e-5)&v['known_owner'];b=v['potential_brow']&~(dep>v['brow_depth']+1e-5);return iso,own,b
views=[(172.5,0),(142.5,0),(125,0),(97.5,0),(157.5,18),(115,-20)];H=D/'held-private';H.mkdir(exist_ok=True);rows={k:[]for k in 'AB'}
board=Image.new('RGB',(3*360,6*300+80),(246,242,236));g=ImageDraw.Draw(board);ft=lambda s:ImageFont.load_default(size=s);g.text((8,5),'PRIVATE Kimi leaf78 · fixed actual native leaf76 · independent held',font=ft(21),fill='#23384a');g.text((8,35),'Source / A envelope / B parabolic lens, actual target near-opaque depth-qualified owner and brow',font=ft(13),fill='#23384a')
for j,(yaw,pitch)in enumerate(views):
 c=Camera(cfg['center_m'],cfg['span_m'],yaw,pitch,size=(S,S));v=observe(data,target,c);avail=v['available_brow'];pot=v['potential_brow'];src=v['source_visible_brow'];orig=v['source_owner']==78;rr,cc=np.where(avail);roi=np.zeros_like(avail)
 if len(rr):roi[max(0,rr.min()-24):min(S,rr.max()+25),max(0,cc.min()-24):min(S,cc.max()+25)]=True
 # actual original face and fixed 76 clay illustration, candidate visibility computed using the full known opaque context.
 P,F=data[3][:2];pp,ff=ctx['h17:76'];P=np.vstack([P,pp]);F=np.vstack([F,ff+len(data[3][0])]);hit,_,_=raster(c(P),F,c.size,False);im=clay(P,F,hit,c)
 for i,k in enumerate(['source','A','B']):
  if k=='source':iso,own,b=v['isolated78'],orig,src
  else:iso,own,b=pred(c,v,models[k])
  img=im.copy();img[own]=[214,96,133];img[b]=[34,194,148];img[avail&~b]=(img[avail&~b]*.45+np.array([207,96,51])*.55).astype('u1');Image.fromarray(img).save(H/f'{j}-{k}-owner.png')
  tile=Image.fromarray(img).crop((S//2-120,S//2-175,S//2+175,S//2+125));tile.thumbnail((345,270));board.paste(tile,(i*360+10,j*300+77));g.text((i*360+10,j*300+58),f'{k} {yaw}° / {pitch:+}°',font=ft(13),fill='#23384a')
  if k=='source':continue
  neg=pot&~src;pr=float((b&src).sum()/src.sum())if src.any()else None;nr=float((~b&neg).sum()/neg.sum())if neg.any()else None;cs=[x for x in [pr,nr]if x is not None]
  rows[k].append({'yaw':yaw,'pitch':pitch,'isolated_IoU':iou(iso,v['isolated78']),'visible_owner_IoU':iou(own,orig),'actual_available_brow_px':int(avail.sum()),'target_eligible_brow_px':int(pot.sum()),'actual_source_brow_visible_px':int(src.sum()),'candidate_brow_visible_px':int(b.sum()),'eligible_positive_recall':pr,'eligible_negative_specificity':nr,'eligible_brow_balanced':float(np.mean(cs))if cs else None,'full_visible_share_error':abs(int(b.sum())-int(src.sum()))/int(avail.sum())if avail.any()else 0.,'false_exposed':int((b&~src).sum()),'false_hidden':int((src&~b).sum()),'contour_px':dist(own,orig,roi)})
board.save(D/'private-held-comparison.jpg',quality=92)
c=Camera(cfg['center_m'],cfg['span_m'],90,0,size=(S,S));z=observe(data,target,c);profile={k:int(pred(c,z,models[k])[2].sum())for k in 'AB'};profile['source']=int(z['source_visible_brow'].sum())
def avg(v):a=[x for x in v if x is not None];return float(np.mean(a))if a else None
res={'source_sha256':q['source_sha256'],'scope':'Single actual source leaf78 four observed support angles. Original actual leaf76 and all external source carrier fixed oracle. New unrelated held views; known fixed context actual physical constraint. Source/candidate assets and imagery private.','candidate_freeze_sha256':sha(D/'candidate-freeze.sha256'),'source_physical':ph['source'],'actual_profile_visible_brow':profile,'arms':{}}
for k in 'AB':
 r=rows[k];a={x:avg([v[n]for v in r])for x,n in [('mean_isolated','isolated_IoU'),('mean_visible_owner','visible_owner_IoU'),('mean_eligible_brow','eligible_brow_balanced'),('mean_full_share_error','full_visible_share_error'),('mean_local_contour_px','contour_px')]};a['worst_full_share_error']=max(v['full_visible_share_error']for v in r);ge=surface(truth[78],models[k],2178);a['true_source_RMS_mm']=ge['source_to_candidate_RMS_mm'];p=ph[k];src=ph['source'];p['new_other_families']=sorted(set(p['external_other_families'])-set(src['external_other_families']));top=p['topology'];g={'native_valid_positive_closed_self0_area':top['Euler']==2 and top['signed_volume_mm3']>0 and not any(top[n]for n in ['boundary','nonmanifold','bad_winding','degenerate']) and p['self']==0 and p['min_area_mm2']>=.01,'held_shape':a['mean_isolated']>=.75 and a['mean_visible_owner']>=.65,'held_brow_and_full_share_profile':a['mean_eligible_brow'] is not None and a['mean_eligible_brow']>=.85 and a['worst_full_share_error']<=.15 and profile[k]==profile['source']==0,'held_near_brow_contour':a['mean_local_contour_px'] is not None and a['mean_local_contour_px']<=4,'true_RMS':a['true_source_RMS_mm']<=3,'no_new_other_external_source_contacts':not p['new_other_families'] and p['external_other_pairs']<=src['external_other_pairs'],'fixed76_strict_zero':p['fixed76_pairs']==0}
 fit=json.load(open(D/f'{k}-fit.json'));res['arms'][k]={'held':r,'aggregate':a,'source_surface':ge,'physical':p,'fit':{n:fit[n]for n in ['initial','selected','evaluations','wall_seconds']},'actual_native_readback_exact':True,'absolute_gates':{'criteria':g,'passed':int(sum(g.values())),'total':len(g),'all_pass':all(g.values())}}
A,B=(res['arms'][k]for k in 'AB');a,b=(r['aggregate']for r in [A,B]);ap,bp=(r['physical']for r in [A,B]);na=ap['fixed76_pairs']+ap['external_other_pairs'];nb=bp['fixed76_pairs']+bp['external_other_pairs'];g={'no_shape_regression_over2pp':all(b[k]>=a[k]-.02 for k in ['mean_isolated','mean_visible_owner']),'no_contour_regression_over1px':b['mean_local_contour_px']<=a['mean_local_contour_px']+1,'true_RMS_noninferiority_and_gain_or_physical_gain':b['true_source_RMS_mm']<=a['true_source_RMS_mm']+.5 and (b['true_source_RMS_mm']<=a['true_source_RMS_mm']-.05 or (na>0 and nb<=.9*na)),'no_brow_regression_over5pp':b['mean_eligible_brow']>=a['mean_eligible_brow']-.05,'no_physical_context_regression':bp['fixed76_pairs']<=ap['fixed76_pairs'] and bp['external_other_pairs']<=ap['external_other_pairs'] and not(set(bp['external_other_families'])-set(ap['external_other_families'])),'B_absolute_all':B['absolute_gates']['all_pass']}
res['comparison']={'criteria':g,'passed':int(sum(g.values())),'total':len(g),'all_pass':all(g.values()),'same_candidate_topology_fixed76_pair_common':len(pairs['A']&pairs['B']),'A_only':len(pairs['A']-pairs['B']),'B_only':len(pairs['B']-pairs['A'])};res['held_evaluation_seconds']=time.monotonic()-start;(D/'result.json').write_text(json.dumps(res,indent=2,allow_nan=False))
print('SOURCE',ph['source'],'profile',profile);print('A',A['aggregate'],A['physical'],A['absolute_gates']);print('B',B['aggregate'],B['physical'],B['absolute_gates']);print('comparison',res['comparison'],'secs',res['held_evaluation_seconds'])
