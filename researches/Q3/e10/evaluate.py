"""Fixed held evaluation after completed independent fits; no optimizer."""
from pathlib import Path
import sys,argparse,json,hashlib,time
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import binary_fill_holes,label
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE/'frozen'))
from compositional_hair import rasterize_mask_fast,extract_significant_holes,camera_basis
from render_views import raster
from hjt_eval_kit import sample_surface_points,symmetric_surface_metrics
from extract import comparison
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
p=argparse.ArgumentParser();p.add_argument('--extraction',type=Path,required=True);p.add_argument('--fits',type=Path,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
assert not args.out.exists();args.out.mkdir(mode=0o700)
cfg=json.loads((HERE/'config.json').read_text());data=json.loads((args.extraction/'extraction.json').read_text());assert data['native']['passed']
gt=np.load(HERE/'private_eval'/'truth_triangles.npy',allow_pickle=False);assert gt.shape==(2345,3,3)
target=np.array(cfg['target_m']);scale=cfg['evaluation_scale_px_per_m'];H=cfg['H_m'];N=512
arms=['native']+(['generated'] if data.get('generated') and data['generated']['passed'] else [])
meshes={'source':gt};ref_masks=np.load(args.extraction/'native.npz',allow_pickle=False)['mask512'];assert ref_masks.shape==(6,N,N)
if data.get('generated') and (args.extraction/'generated.npz').exists():gen_masks=np.load(args.extraction/'generated.npz',allow_pickle=False)['mask512']
else:gen_masks=None
gtpts=sample_surface_points(gt,15000,42)
selfnoise=symmetric_surface_metrics(gtpts,sample_surface_points(gt,15000,43),H)
def maskdepth(mesh,y,p):
 return rasterize_mask_fast(mesh,target,scale,y,p,size=N,backface_cull=False,return_depth=True)
def metrics(m,pred,d,dep):
 z=comparison(m,pred);shared=m&pred
 hole=extract_significant_holes(m,min_area=max(20,int(N*N*.0008)),min_frac=.04)
 pred_hole=extract_significant_holes(pred,min_area=max(20,int(N*N*.0008)),min_frac=.04)
 z.update(depth_mae_over_H=float(np.mean(np.abs(d[shared]-dep[shared]))/H) if shared.any() else None,
          true_significant_hole_pixels=int(hole.sum()),true_holes_filled_pixels=int((hole&pred).sum()),pred_significant_hole_pixels=int(pred_hole.sum()),pred_hole_false_empty_pixels=int((pred_hole&m).sum()))
 return z
def split_summary(rows):
 h=sum(z['true_significant_hole_pixels'] for z in rows);fh=sum(z['true_holes_filled_pixels'] for z in rows)
 p=sum(z['pred_significant_hole_pixels'] for z in rows);fp=sum(z['pred_hole_false_empty_pixels'] for z in rows)
 d=[z['depth_mae_over_H'] for z in rows if z['depth_mae_over_H'] is not None]
 return dict(n=len(rows),iou_mean=float(np.mean([z['iou'] for z in rows])),iou_min=float(np.min([z['iou'] for z in rows])),depth_mae_over_H_mean=float(np.mean(d)) if d else None,true_significant_hole_pixels=h,true_hole_fill_fraction=fh/h if h else None,pred_significant_hole_pixels=p,pred_false_empty_hole_fraction=fp/p if p else None,per_view=rows)
def topology(tris):
 # 1um grid weld structural diagnostic only, no source alteration.
 q=np.rint(tris.reshape(-1,3)*1e6).astype(np.int64);_,ix=np.unique(q,axis=0,return_inverse=True);T=ix.reshape(-1,3);V=int(ix.max()+1)
 edge=np.sort(np.concatenate([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]],axis=0),axis=1);E,c=np.unique(edge,axis=0,return_counts=True)
 u=np.arange(V)
 def find(a):
  while a!=u[a]:u[a]=u[u[a]];a=u[a]
  return a
 for a,b in E:
  a,b=find(a),find(b)
  if a!=b:u[b]=a
 return dict(triangles=len(T),grid_1um_vertices=V,vertex_masses=len({find(i) for i in range(V)}),boundary_edges=int((c==1).sum()),nonmanifold_edges=int((c>2).sum()),index_degenerate_triangles=int(((T[:,0]==T[:,1])|(T[:,0]==T[:,2])|(T[:,1]==T[:,2])).sum()))
splits={'train-truth':[(x,0) for x in cfg['fit_yaws']],'held11':cfg['held11'],'held8':cfg['held8']}
result={'source_sha256':cfg['source_sha256'],'config_sha256':sha(HERE/'config.json'),'extraction_sha256':sha(args.extraction/'extraction.json'),'source_topology':topology(gt),'source_self_sample_floor':selfnoise,'source_native_triangles':len(gt),'H_m':H,'reference_drift':data,'arms':{}}
for arm in arms:
 folder=args.fits/arm;rec=json.loads((folder/'fit-receipt.json').read_text());mesh=np.load(folder/'reconstruction.npy',allow_pickle=False);assert rec['mesh_sha256']==sha(folder/'reconstruction.npy') and rec['packet_sha256']==sha(args.extraction/f'{arm}.npz')
 meshes[arm]=mesh;S={}
 for key,cams in splits.items():
  rows=[]
  for i,(y,pitch) in enumerate(cams,1):
   source=np.load(HERE/'private_eval'/f'{key}-{i}.npz',allow_pickle=False);m=source['mask'];d=source['depth'];pred,dep=maskdepth(mesh,y,pitch)
   z=metrics(m,pred,d,dep);z.update(ordinal=i,yaw=y,pitch=pitch)
   if key=='train-truth':
    assert np.array_equal(m,ref_masks[i-1])
    z['iou_to_native_picture']=comparison(ref_masks[i-1],pred)['iou']
    z['iou_to_generated_picture']=comparison(gen_masks[i-1],pred)['iou'] if gen_masks is not None else None
   rows.append(z)
  S[key]=split_summary(rows)
 r={'fit':rec,'topology':topology(mesh),'surface_3d':symmetric_surface_metrics(gtpts,sample_surface_points(mesh,15000,42),H),'splits':S}
 if gen_masks is not None:r['train_iou_to_generated_mean']=float(np.mean([z['iou_to_generated_picture'] for z in S['train-truth']['per_view']]))
 result['arms'][arm]=r
if 'generated' in result['arms']:
 n=result['arms']['native'];g=result['arms']['generated'];delta={'held11_iou_generated_minus_native':g['splits']['held11']['iou_mean']-n['splits']['held11']['iou_mean'],'held8_iou_generated_minus_native':g['splits']['held8']['iou_mean']-n['splits']['held8']['iou_mean'],'true_sym_rms_H_generated_minus_native':g['surface_3d']['sym_rms_over_H']-n['surface_3d']['sym_rms_over_H']}
 result['matched_delta']=delta;result['predeclared_degradation_gate']={'held11_iou_loss_at_least_0_03':delta['held11_iou_generated_minus_native']<=-.03,'true_rms_H_increase_at_least_0_005':delta['true_sym_rms_H_generated_minus_native']>=.005}
else:result['disposition']='Generated input inadmissible or absent: no paired reconstruction, native baseline only.'
# Complete metric receipt before any visualization. No raw vertices in receipt.
out=args.out/'result.json';out.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')
def clay(mesh,y,pitch,S=320):
 r,u,f=camera_basis(y,pitch);X=mesh.reshape(-1,3)-target;sc=S*.8/cfg['span_m'];proj=np.stack([S/2+sc*(X@r),S/2-sc*(X@u),X@f],axis=-1);tri=np.arange(len(mesh)*3).reshape(-1,3)
 hit,_,_=raster(proj,tri,(S,S),one_sided=False);mask=hit>=0;n=np.cross(mesh[:,1]-mesh[:,0],mesh[:,2]-mesh[:,0]);n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-30);C=np.stack([n@r,n@u,n@f],axis=-1);C=np.where(C[:,2:]<0,-C,C);l=np.array([-.35,.55,.76]);l/=np.linalg.norm(l);shade=.47+.53*np.clip(C@l,0,1)
 im=np.full((S,S,3),255,np.uint8);im[mask]=(np.array([158,122,202])*shade[hit[mask],None]).astype(np.uint8);return Image.fromarray(im)
f='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';font=ImageFont.truetype(f,20);small=ImageFont.truetype(f,15)
views=[(0,0),(90,0),(22.5,0),(0,25)]
size=320;gap=18;top=62;rows=list(meshes);W=(size+gap)*len(views)+gap;Hpx=top+(size+32)*len(rows)+34
im=Image.new('RGB',(W,Hpx),'#f5f3ee');D=ImageDraw.Draw(im);D.text((gap,12),'Q3/e10 — actual source vs same frozen reconstruction',font=font,fill='#253d52');D.text((gap,38),'Fixed true-camera gauge; first two views fit, latter two held; clay, not textured appearance.',font=small,fill='#38586f')
for i,(arm,mesh) in enumerate(meshes.items()):
 y0=top+i*(size+32);D.text((gap,y0),arm,fill='#253d52',font=font)
 for j,(y,pitch) in enumerate(views):
  x=gap+j*(size+gap);im.paste(clay(mesh,y,pitch),(x,y0+28));D.text((x+2,y0+29),f'{y:g}° / {pitch:g}°',font=small,fill='#253d52')
im.save(args.out/'actual-comparison.jpg',quality=92,optimize=True)
print('verified result',out,sha(out));print(json.dumps({'arms':{k:{'held11_iou':v['splits']['held11']['iou_mean'],'held8_iou':v['splits']['held8']['iou_mean'],'surface':v['surface_3d'],'ntris':v['fit']['n_tris'],'fit_iou':v['fit']['fit_iou'],'true_train_iou':v['splits']['train-truth']['iou_mean'],'ai_train_iou':v.get('train_iou_to_generated_mean')} for k,v in result['arms'].items()},'delta':result.get('matched_delta'),'drift':data.get('mean_direct_iou')},indent=2))
