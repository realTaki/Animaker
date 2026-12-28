from pathlib import Path
import sys,json,hashlib,collections,math,os
import numpy as np
from scipy.spatial import cKDTree
from PIL import Image
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'frozen'))
from posed_glb import PosedGLB
from render_views import raster
from compositional_hair import camera_basis,rasterize_mask_fast
src=Path(os.environ['ANIMAKE_GIRLA_VRM'])
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(src)=='3e8227dc015855987713dda4cac03ef842a403b700d86ac8c3cedd13738a24f2'
M=PosedGLB(src);parts={p.name:p for p in M.parts()}
def union_map(n,pairs):
 u=np.arange(n)
 def find(a):
  while a!=u[a]:u[a]=u[u[a]];a=u[a]
  return a
 for a,b in pairs:
  a,b=find(a),find(b)
  if a!=b:u[b]=a
 return np.array([find(i) for i in range(n)])
def components(P,T):
 w=union_map(len(P),cKDTree(P).query_pairs(1e-7,output_type='ndarray'));edges=np.concatenate((w[T][:,[0,1]],w[T][:,[1,2]],w[T][:,[2,0]]))
 cc=union_map(len(P),np.unique(np.sort(edges,axis=1),axis=0));group=cc[w[T[:,0]]]
 return [np.flatnonzero(group==g) for g in np.unique(group)]
all_tris=[];selected=[]
for name in ('other/3','kemomimi/0'):
 p=parts[name];assert p.two_sided
 vi=np.unique(p.triangles);ix=np.full(len(p.points),-1);ix[vi]=np.arange(len(vi));P=p.points[vi];T=ix[p.triangles]
 for faces in components(P,T):
  n=len(faces);Y=P[T[faces]][:,:,1]
  take=(name=='other/3' and (n in (875,846,450,44) or n==48 and Y.min()>.9)) or (name=='kemomimi/0' and n==34)
  if take:
   all_tris.append(P[T[faces]]);selected.append({'part':name,'triangles':n,'original_min_y_m':float(Y.min())})
assert sorted(map(len,all_tris))==[34,44,48,48,450,846,875]
gt0=np.concatenate(all_tris);gt=gt0[:,:,[0,2,1]]*np.array([-1,1,1])
assert gt.shape==(2345,3,3)
lo=gt.min((0,1));hi=gt.max((0,1));target=(lo+hi)/2;span=float((hi-lo).max());height=float(hi[2]-lo[2])
fit_yaws=[0,45,90,-45,-90,180];held11=[(22.5,0),(-22.5,0),(67.5,0),(-67.5,0),(112.5,0),(-112.5,0),(157.5,0),(-157.5,0),(0,25),(0,-25),(180,25)]
held8=[(15,20),(-15,-20),(75,-15),(-75,15),(135,20),(-135,-20),(165,-10),(-165,10)]
N=512;scale=N*.8/span;tri=np.arange(len(gt)*3).reshape(-1,3);pts=gt.reshape(-1,3)
def rendering(yaw,pitch):
 r,u,f=camera_basis(yaw,pitch);X=(pts-target);proj=np.stack([N/2+scale*(X@r),N/2-scale*(X@u),X@f],axis=-1)
 hit,bar,near=raster(proj,tri,(N,N),one_sided=False);mask=hit>=0
 exact,depth=rasterize_mask_fast(gt,target,scale,yaw,pitch,size=N,backface_cull=False,return_depth=True)
 delta=int((mask!=exact).sum());assert delta<=4,delta
 n=np.cross(gt[:,1]-gt[:,0],gt[:,2]-gt[:,0]);n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-30)
 C=np.stack([n@r,n@u,n@f],axis=-1);C=np.where(C[:,2:]<0,-C,C)
 light=np.array([-.35,.55,.76]);light/=np.linalg.norm(light);shade=.47+.53*np.clip(C@light,0,1)
 im=np.full((N,N,3),255,np.uint8);im[mask]=(np.array([158,122,202])*shade[hit[mask],None]).astype(np.uint8)
 assert np.array_equal(im.min(2)<230,mask)
 return im,exact,depth,delta
private=HERE/'private_eval';private.mkdir(mode=0o700)
train=HERE/'train';train.mkdir(mode=0o700)
sheet=Image.new('RGB',(N*3,N*2),'white');checks=[]
for i,y in enumerate(fit_yaws):
 im,m,d,delta=rendering(y,0);Image.fromarray(im).save(train/f'view-{i+1}.png');sheet.paste(Image.fromarray(im),((i%3)*N,(i//3)*N))
 np.savez_compressed(private/f'train-truth-{i+1}.npz',mask=m,depth=d)
 checks.append({'ordinal':i+1,'yaw':y,'pitch':0,'native_mask_pixels':int(m.sum()),'pixel_delta_fast_vs_native':delta,'tile_sha256':sha(train/f'view-{i+1}.png')})
for name,cams in [('held11',held11),('held8',held8)]:
 for i,(y,p) in enumerate(cams):
  im,m,d,delta=rendering(y,p);np.savez_compressed(private/f'{name}-{i+1}.npz',mask=m,depth=d)
np.save(private/'truth_triangles.npy',gt,allow_pickle=False)
sheet.save(HERE/'native-train-sheet.png',compress_level=9)
cfg={'source_sha256':sha(src),'source_license':'CC0 creator catalog explicit; embedded licenseName Other, modify/commercial/redistribute allowed','source_catalog':'https://hub.vroid.com/en/characters/5271108759876567944/models/6364672505953706157','source_native_triangles':len(gt),'isolation':selected,'source_position_masses':7,'frame':'solver [-sourceX, sourceZ, sourceY]', 'target_m':target.tolist(),'span_m':span,'H_m':height,'fit_yaws':fit_yaws,'held11':held11,'held8':held8,'train_sheet_layout':[3,2],'tile_px':N,'sheet_sha256':sha(HERE/'native-train-sheet.png'),'fit_size':128,'fit_scale_px_per_m':128*.8/span,'evaluation_scale_px_per_m':N*.8/span,'fit_arm':'arm4_multi_primitive','max_tris_budget':1680,'max_layer2_parts':9,'hole_weight':.40,'surface_samples':15000,'surface_seed':42,'train_checks':checks}
(HERE/'config.json').write_text(json.dumps(cfg,indent=2,sort_keys=True,allow_nan=False)+'\n')
print(json.dumps(cfg,indent=2))
