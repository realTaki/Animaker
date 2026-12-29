from pathlib import Path
import sys,time,json,hashlib
import numpy as np
from scipy.ndimage import binary_erosion,distance_transform_edt
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parent;from source import Camera,load,observe,IDS,sha,R,raster,clay
from posed_glb import PosedGLB
from strict_crossing_gate import exact
from surface_metrics import geometry_top,strict,surface
start=time.monotonic()
for l in (D/'candidate-freeze.sha256').read_text().splitlines():h,p=l.split('  ',1);assert sha(D/p)==h
d,target,truth,ctx=load();q=json.load(open(D/'train/packet.json'));cfg=q['camera'];S=cfg['size'];ids=IDS;models={'source':truth};raw={}
for k in'AB':
 m=PosedGLB(D/f'candidate-private/{k}.glb');a=np.load(D/f'candidate-private/{k}.npz');F=a['F'];g={}
 for i,p in zip(ids,m.parts()):
  assert np.array_equal(p.points,a[f'P{i}'].astype('f4')) and np.array_equal(p.triangles,F)
  g[i]=(p.points,p.triangles)
 assert len(g)==2;models[k]=g
def physical(m):
 top={};pairs=set();out={}
 for i,(p,f)in m.items():
  top[i]={'topology':geometry_top(p,f),'self':len(exact(p,f,np.ones(len(f),bool)))}
  for j,(pp,ff)in m.items():
   if j>i:pairs.update((i,j,int(x),int(y))for x,y in strict(p,f,pp,ff))
  for k,(pp,ff)in ctx.items():
   rr=strict(p,f,pp,ff)
   if len(rr):out[f'{i}|{k}']=len(rr)
 return {'member':top,'self_total':sum(v['self']for v in top.values()),'internal_total':len(pairs),'external_pairs':sum(out.values()),'external_families':out},pairs
phy={};pair={}
for k,m in models.items():phy[k],pair[k]=physical(m)
def iou(a,b):
 de=int((a|b).sum());return float((a&b).sum()/de)if de else None
def edge(mask):return mask&~binary_erosion(mask)
def dist(a,b,roi):
 x=edge(a)&roi;y=edge(b)&roi
 if not x.any() and not y.any():return None
 if not x.any()or not y.any():return float(2*S)
 return float((distance_transform_edt(~y)[x].mean()+distance_transform_edt(~x)[y].mean())*.5)
def pred(c,v,g):
 ds=[];masks=[]
 for i in ids:
  P,F=g[i];h,_,dep=raster(c(P),F,c.size,False);ds.append(dep);masks.append(h>=0)
 d=np.max(ds,axis=0);own=np.where((d>v['fixed_depth']+1e-5)&v['known_owner'],np.asarray(ids)[np.argmax(ds,axis=0)],0)
 b=v['potential_brow']&~(d>v['brow_depth']+1e-5);return own,masks,b
H=D/'held-private';H.mkdir(exist_ok=True);allrows={k:[]for k in 'AB'}
# true source full composition via alpha-aware masks plus private illustrative actual clay renders.
board=Image.new('RGB',(3*360,6*300+80),(246,242,236));dr=ImageDraw.Draw(board);font=lambda s:ImageFont.load_default(size=s);dr.text((8,7),'PRIVATE Kimi actual near-brow leaves · held independent views',font=font(22),fill='#21374b');dr.text((8,40),'Source / A / B ; actual fixed face, owner visibility and physical brow. Other source hair omitted in display only.',font=font(13),fill='#21374b')
views=[(165,0),(150,0),(120,0),(105,0),(150,12),(120,-12)]
for j,(yaw,pitch)in enumerate(views):
 c=Camera(cfg['center_m'],cfg['span_m'],yaw,pitch,size=(S,S));v=observe(d,target,c);available=v['available_brow'];pot=v['potential_brow'];src=v['source_visible_brow'];own0=v['source_owner'];rr,cc=np.where(available);roi=np.zeros_like(available)
 if len(rr):roi[max(0,rr.min()-24):min(S,rr.max()+25),max(0,cc.min()-24):min(S,cc.max()+25)]=True
 # Source/candidate alpha-safe near-opaque projection plus target clay. For visual review, fixed non-target hair source included as dark clay within opaque fixed context, source-derived pixels private only.
 face=d[3];fv,fF=face[:2];hh,_,_=raster(c(fv),fF,c.size,False);im=clay(fv,fF,hh,c)
 for m,k in enumerate(['source','A','B']):
  if k=='source':own,masks,b=own0,[v[f'isolated{i}']for i in ids],src
  else:own,masks,b=pred(c,v,models[k])
  pic=im.copy();pic[own==76]=[76,173,211];pic[own==78]=[211,93,137];pic[b]=[30,197,147];pic[available&~b]=(pic[available&~b]*.4+np.array([214,96,59])*.6).astype('u1')
  Image.fromarray(pic).save(H/f'{j}-{k}-owner.png')
  bbox=(S//2-120,S//2-175,S//2+175,S//2+125);tile=Image.fromarray(pic).crop(bbox);tile.thumbnail((345,267));board.paste(tile,(m*360+10,j*300+75));dr.text((m*360+10,j*300+58),f'{k} {yaw}° / {pitch:+}°',font=font(13),fill='#21374b')
  if k=='source':continue
  neg=pot&~src;pr=float((b&src).sum()/src.sum())if src.any()else None;nr=float((~b&neg).sum()/neg.sum())if neg.any()else None;classes=[x for x in (pr,nr)if x is not None];olap=v['isolated76']&v['isolated78']&(own0>0)&v['known_owner']
  allrows[k].append({'yaw':yaw,'pitch':pitch,'isolated_member_IoU':{str(i):iou(x,v[f'isolated{i}'])for i,x in zip(ids,masks)},'visible_member_IoU':{str(i):iou(own==i,own0==i)for i in ids},'source_overlap_owner_accuracy':float((own[olap]==own0[olap]).mean())if olap.any()else None,'available_brow_px':int(available.sum()),'target_eligible_brow_px':int(pot.sum()),'source_visible_brow_px':int(src.sum()),'candidate_visible_brow_px':int(b.sum()),'eligible_positive_recall':pr,'eligible_negative_specificity':nr,'eligible_balanced_brow':float(np.mean(classes))if classes else None,'visible_share_abs_error':abs(int(b.sum())-int(src.sum()))/int(available.sum())if available.any()else 0.,'false_exposed':int((b&~src).sum()),'false_hidden':int((src&~b).sum()),'local_contour_px':dist(own>0,own0>0,roi)})
board.save(D/'private-held-comparison.jpg',quality=92)
# Fixed90 check explicitly not an eligible objective improvement.
c=Camera(cfg['center_m'],cfg['span_m'],90,0,size=(S,S));v=observe(d,target,c);profile={k:int(pred(c,v,g)[2].sum())for k,g in models.items()if k!='source'};profile['source']=int(v['source_visible_brow'].sum())
res={'source_sha256':q['source_sha256'],'scope':'Native Kimi actual separately observed closed fringe leaves; near-opaque geometry physical only, no material transparency changes, no public source-specific image/mesh/coordinate data.','candidate_freeze_sha256':sha(D/'candidate-freeze.sha256'),'source_physical':phy['source'],'source_profile_brow':profile,'arms':{}}
def avg(values):
 a=[v for v in values if v is not None];return float(np.mean(a))if a else None
for k in 'AB':
 rows=allrows[k];a={'mean_isolated':avg([v for r in rows for v in r['isolated_member_IoU'].values()]),'mean_visible_owner':avg([v for r in rows for v in r['visible_member_IoU'].values()]),'mean_source_overlap_owner':avg([r['source_overlap_owner_accuracy']for r in rows]),'mean_eligible_brow_balanced':avg([r['eligible_balanced_brow']for r in rows]),'mean_visible_share_error':avg([r['visible_share_abs_error']for r in rows]),'worst_visible_share_error':max(r['visible_share_abs_error']for r in rows),'mean_local_contour_px':avg([r['local_contour_px']for r in rows])}
 geo={i:surface(truth[i],models[k][i],21280+i)for i in ids};a['mean_true_surface_RMS_mm']=avg([v['source_to_candidate_RMS_mm']for v in geo.values()]);f=phy[k];areas=[]
 for i,(p,faces)in models[k].items():
  t=p[faces];areas.extend((np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)*.5*1e6).tolist())
 source0=phy['source'];novel=sorted(set(f['external_families'])-set(source0['external_families']));f['novel_external_families']=novel;f['min_area_mm2']=min(areas)
 g={'native_closed_positive_no_self_min_area':all(v['topology']['Euler']==2 and v['topology']['signed_volume_mm3']>0 and not any(v['topology'][z]for z in ['boundary','nonmanifold','bad_winding','degenerate'])for v in f['member'].values()) and not f['self_total'] and min(areas)>=.01,'held_isolated_and_visible':a['mean_isolated']>=.75 and a['mean_visible_owner']>=.65,'held_eligible_brow_and_full_share_and_profile':a['mean_eligible_brow_balanced'] is not None and a['mean_eligible_brow_balanced']>=.85 and a['worst_visible_share_error']<=.15 and profile[k]==profile['source']==0,'held_local_contour':a['mean_local_contour_px'] is not None and a['mean_local_contour_px']<=4,'true_corresponding_mean_RMS':a['mean_true_surface_RMS_mm']<=3,'no_new_external_source_context':not novel and f['external_pairs']<=source0['external_pairs'],'internal_no_source_count_increase':f['internal_total']<=source0['internal_total']}
 fit=json.load(open(D/f'{k}-fit.json'));res['arms'][k]={'held':rows,'aggregate':a,'per_member_surface':geo,'physical':f,'fit':{x:fit[x]for x in ['initial','selected','evaluations','wall_seconds']},'native_readback_exact':True,'absolute_gates':{'criteria':g,'passed':int(sum(g.values())),'total':len(g),'all_pass':all(g.values())}}
A,B=(res['arms'][k]for k in 'AB');a,b=(x['aggregate']for x in (A,B));ap,bp=(x['physical']for x in (A,B))
g={'eligible_brow_gain_5pp':b['mean_eligible_brow_balanced']>=a['mean_eligible_brow_balanced']+.05,'no_isolated_or_visible_regression_over2pp':all(b[k]>=a[k]-.02 for k in ['mean_isolated','mean_visible_owner']),'no_contour_regression_over1px':b['mean_local_contour_px']<=a['mean_local_contour_px']+1,'no_RMS_regression_over_point5mm':b['mean_true_surface_RMS_mm']<=a['mean_true_surface_RMS_mm']+.5,'no_new_physical_contact_regression':bp['self_total']<=ap['self_total'] and bp['internal_total']<=ap['internal_total'] and bp['external_pairs']<=ap['external_pairs'] and not(set(bp['external_families'])-set(ap['external_families'])),'B_absolute_all':B['absolute_gates']['all_pass']}
res['comparison']={'criteria':g,'passed':int(sum(g.values())),'total':len(g),'all_pass':all(g.values()),'A_B_common_internal_pairs':len(pair['A']&pair['B']),'A_only':len(pair['A']-pair['B']),'B_only':len(pair['B']-pair['A'])};res['wall_seconds']=time.monotonic()-start;(D/'result.json').write_text(json.dumps(res,indent=2,allow_nan=False));print('SRC',phy['source'],'PROFILE',profile);print('A',a,ap,A['absolute_gates']);print('B',b,bp,B['absolute_gates']);print(res['comparison'],res['wall_seconds'])
