from pathlib import Path
import os
import sys,json,hashlib,time
import numpy as np
from scipy.ndimage import binary_erosion,distance_transform_edt
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parent;R=Path(os.environ['ANIMAKE_REPO']).resolve();sys.path.insert(0,str(R/'base/qa'))
from render_views import Camera,raster,clay
from strict_crossing_gate import exact,cross_exact
from posed_glb import PosedGLB
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();start=time.monotonic()
for l in (D/'candidate-freeze.sha256').read_text().splitlines():h,p=l.split('  ',1);assert sha(D/p)==h
d=np.load(D/'private-native.npz');q=json.load(open(D/'train/packet.json'));cfg=q['camera'];S=cfg['S'];ctr=cfg['center_m'];span=cfg['span_m'];s=np.load(D/'private-patch-selection.npz');F=d['f19_1'];P=d['p19_1'];sel=s['face_ids'];free=s['free_ids'];U=s['vertices'];fl=s['patch_local_faces'];b=s['boundary_ids'];ch=np.isin(np.arange(len(F)),sel);P0=P.copy()
base={f'm{k}':(d[f'p{k}'],d[f'f{k}'])for k in [0,1,7,8,20,22,23,24,25,26,27,29,30]};other={f'h{i}':(d[f'p19_{i}'],d[f'f19_{i}'])for i in range(2,9)};brows={f'b{i}':(d[f'p28_{i}'],d[f'f28_{i}'])for i in (1,2)};fixed={**base,**other,**brows,'fixed_h1':(P,F[~ch])}
ctx={**base,**other,**brows};models={'source':P}
for k in 'AB':
 n=np.load(D/f'candidate-private/{k}-native.npz');assert np.array_equal(n['faces'],F) and np.array_equal(n['points'][np.setdiff1d(np.arange(len(P)),free)],P[np.setdiff1d(np.arange(len(P)),free)])
 m=PosedGLB(D/f'candidate-private/{k}-native.glb');pa=list(m.parts());assert len(pa)==1 and np.array_equal(pa[0].triangles,F) and np.array_equal(pa[0].points,n['points'].astype('f4').astype(float));models[k]=n['points']
def combined(cam,parts):
 vv=[];ff=[];name=[];ran={};start=0;off=0
 for k,(p,f) in parts.items():vv.append(p);ff.append(f+off);name.append(k);ran[k]=(start,start+len(f));off+=len(p);start+=len(f)
 p=np.vstack(vv);f=np.vstack(ff);h,_,near=raster(cam(p),f,cam.size,False)
 mask={k:(h>=a)&(h<b)for k,(a,b)in ran.items()}
 return mask,near,clay(p,f,h,cam)
def iou(a,b):
 return float((a&b).sum()/(a|b).sum()) if (a|b).any()else None
def edg(a):return a&~binary_erosion(a)
def contour(a,b,roi):
 aa=edg(a)&roi;bb=edg(b)&roi
 if not aa.any() and not bb.any():return None
 if not aa.any() or not bb.any():return 2*S
 return float((distance_transform_edt(~bb)[aa].mean()+distance_transform_edt(~aa)[bb].mean())/2)
def pairs(v):
 z=exact(v,F,ch);ret={}
 for k,(p,f) in ctx.items():
  cross=cross_exact(v,F,p,f,selected_a=ch)
  if len(cross):ret[k]=cross.tolist()
 return set(map(tuple,z.tolist())),{(k,int(x),int(y))for k,v2 in ret.items()for x,y in v2}
ps={k:pairs(v)for k,v in models.items()}
orig=json.load(open(D/'private-physical-baseline.json'));assert ps['source'][0]==set(map(tuple,orig['actual_source_patch_intrashell_pairs'])) and not ps['source'][1]
A=D/'held-private';A.mkdir(exist_ok=True)
stats={k:[]for k in 'AB'}
for j,(yaw,pitch)in enumerate([(165,0),(150,0),(120,0),(105,0),(150,12),(120,-12)]):
 c=Camera(ctr,span,yaw,pitch,size=(S,S));z,dp,_=combined(c,fixed);potential=z['b2'];fy,fx=np.where(potential);assert len(fy)>0
 roi=np.zeros_like(potential);roi[max(0,fy.min()-24):min(S,fy.max()+25),max(0,fx.min()-24):min(S,fx.max()+25)]=True
 met={};color={}
 for k,p in models.items():
  h,_,dep=raster(c(p[U]),fl,c.size,False);iso=h>=0;vis=iso&(dep>dp);brow=potential&~vis;old,_,im=combined(c,{**base,**other,**brows,'h1':(p,F)});fringe=old['h1'].copy()
  for name in other:fringe|=old[name]
  assert np.array_equal(old['b2'],brow),(k,yaw,pitch,int((old['b2']!=brow).sum()))
  met[k]={'isolated':iso,'visible':vis,'brow':brow,'fringe':fringe}
  color[k]=im.copy();color[k][brow]=[33,194,207];color[k][potential&~brow]=(color[k][potential&~brow]*.45+np.array([217,85,75])*.55).astype('u1')
  Image.fromarray(im).save(A/f'{j}-{k}-clay.png');Image.fromarray(color[k]).save(A/f'{j}-{k}-brow.png')
 base_m=met['source']
 for k in 'AB':
  v=met[k];b0=base_m['brow'];neg=potential&~b0;pred=v['brow'];posrec=float((pred&b0).sum()/b0.sum())if b0.any() else None;negrec=float((~pred&neg).sum()/neg.sum())if neg.any()else None
  stats[k].append({'yaw':yaw,'pitch':pitch,'isolated_patch_IoU':iou(v['isolated'],base_m['isolated']),'visible_patch_IoU':iou(v['visible'],base_m['visible']),'full_fringe_IoU':iou(v['fringe'],base_m['fringe']),'potential_brow_pixels':int(potential.sum()),'source_visible_brow_px':int(b0.sum()),'candidate_visible_brow_px':int(pred.sum()),'visible_brow_IoU':iou(pred,b0),'positive_recall':posrec,'negative_specificity':negrec,'balanced_brow_accuracy':float(np.mean([x for x in [posrec,negrec]if x is not None])),'false_exposed_px':int((pred&neg).sum()),'false_occluded_px':int((~pred&b0).sum()),'visible_fraction_abs_error':abs(int(pred.sum())-int(b0.sum()))/int(potential.sum()),'local_fringe_contour_px':contour(v['fringe'],base_m['fringe'],roi)})
res={'scope':'Actual Carlotta source rest opaque near-brow local reconstruction. All original and derivative source geometry/images private. Only aggregate scalars/code/attribution shareable. Same actual native source topology and boundary scaffold; target interior never fit input.','source_sha256':'cfe44a45f37cbd96566819e8d950da501fbcaf60145893d743b4bc34964acf76','candidate_freeze_sha256':sha(D/'candidate-freeze.sha256'),'source':{'full_h1_T':len(F),'local_patch_T':len(sel),'free_vertices':len(free),'boundary_vertices':len(b),'actual_source_intrashell_strict_pairs':len(ps['source'][0]),'actual_source_external_strict_pairs':len(ps['source'][1])},'arms':{}}
for k in 'AB':
 a=stats[k];agg={p:float(np.mean([x[p]for x in a if x[p]is not None]))for p in ['isolated_patch_IoU','visible_patch_IoU','full_fringe_IoU','balanced_brow_accuracy','visible_fraction_abs_error','local_fringe_contour_px']};qv=models[k];tri=qv[F[sel]];area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)*.5*1e6;delta=np.linalg.norm(qv[free]-P[free],axis=1)*1000;rms=float(np.sqrt(np.mean(delta**2)));v,e=ps[k];s0,e0=ps['source'];phy={'min_area_mm2':float(area.min()),'area_below_point01mm2':int((area<.01).sum()),'true_free_vertex_rms_mm':rms,'true_free_vertex_p95_mm':float(np.percentile(delta,95)),'intrashell_strict_pairs':len(v),'retained_source_intrashell_pairs':len(v&s0),'new_intrashell_pairs':len(v-s0),'removed_source_intrashell_pairs':len(s0-v),'external_strict_pairs':len(e),'new_external_pairs':len(e-e0),'external_by_context':{c:sum(z[0]==c for z in e)for c in sorted(set(z[0]for z in e))}}
 gates={'native_exact_boundary_outside_indices_min_area':bool(area.min()>=.01),'held_patch_shape':agg['isolated_patch_IoU']>=.75 and agg['visible_patch_IoU']>=.65,'held_brow_balanced_and_fraction':agg['balanced_brow_accuracy']>=.85 and max(x['visible_fraction_abs_error']for x in a)<=.15,'held_contour':agg['local_fringe_contour_px']<=4,'true_free_RMS':rms<=3,'no_new_external':len(e-e0)==0,'intrashell_no_count_increase':len(v)<=len(s0)}
 fit=json.load(open(D/f'{k}-fit-receipt.json'))
 res['arms'][k]={'held':a,'aggregate':agg,'physical':phy,'absolute_gates':{'criteria':gates,'passed':sum(gates.values()),'total':len(gates),'all':all(gates.values())},'fit':{v:fit[v]for v in ('evaluations','wall_seconds','initial','selected')},'native_GLTF_readback_exact':True}
A0,B0=(res['arms'][k]for k in 'AB');ag,bg=A0['aggregate'],B0['aggregate'];ap,bp=A0['physical'],B0['physical'];g={'held_brow_gain_5pp':bg['balanced_brow_accuracy']>=ag['balanced_brow_accuracy']+.05,'no_patch_IoU_regression_over_2pp':all(bg[z]>=ag[z]-.02 for z in ('isolated_patch_IoU','visible_patch_IoU')),'no_contour_regression_over_1px':bg['local_fringe_contour_px']<=ag['local_fringe_contour_px']+1,'no_RMS_regression_over_point5mm':bp['true_free_vertex_rms_mm']<=ap['true_free_vertex_rms_mm']+.5,'no_extra_novel_strict_contacts_vs_A':bp['new_intrashell_pairs']<=ap['new_intrashell_pairs'] and not (ps['B'][1]-ps['A'][1]),'absolute_B_all':B0['absolute_gates']['all']}
res['comparison']={'criteria':g,'passed':sum(g.values()),'total':len(g),'all':all(g.values()),'A_B_same_index_pairs_common':len(ps['A'][0]&ps['B'][0]),'A_only':len(ps['A'][0]-ps['B'][0]),'B_only':len(ps['B'][0]-ps['A'][0])}
res['wall_seconds']=time.monotonic()-start;(D/'result.json').write_text(json.dumps(res,indent=2,allow_nan=False));print('A',A0['aggregate'],A0['physical'],A0['absolute_gates']);print('B',B0['aggregate'],B0['physical'],B0['absolute_gates']);print(res['comparison'],'elapsed',res['wall_seconds'])
# Real private comparison board.
font=lambda size:ImageFont.load_default(size=size)
T=330;board=Image.new('RGB',(3*T,6*T+88),(246,243,237));dr=ImageDraw.Draw(board);dr.text((8,6),'PRIVATE actual opaque fringe / near brow',font=font(23),fill='#263946');dr.text((8,40),'Source vs A vs B | actual held views, cyan visible; coral actually occluded / potential brow',font=font(14),fill='#263946')
for j,a in enumerate(stats['A']):
 for k,arm in enumerate(['source','A','B']):
  i=Image.open(D/'held-private'/f'{j}-{arm}-brow.png').convert('RGB');i=i.crop((S//2-210,S//2-85,S//2+210,S//2+175)).resize((T-12,int(T*260/420)),Image.Resampling.LANCZOS)
  board.paste(i,(k*T+6,j*T+95));dr.text((k*T+8,j*T+305),f'{arm} {a["yaw"]}°/{a["pitch"]:+}°',font=font(14),fill='#263946')
board.save(D/'private-held-comparison.jpg',quality=92)
