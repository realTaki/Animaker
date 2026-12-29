"""Producer-only actual native hem topology and visible quantized observation marks."""
from pathlib import Path
import os,sys,hashlib,json,collections
import numpy as np
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw,ImageFont
H=Path(__file__).resolve().parent;S=Path(os.environ.get('ANIMAKE_DONOR_HELPERS',H.parent/'animake-siroinosotai62'));E=Path(os.environ.get('ANIMAKE_RENDER_HELPERS',H.parent/'animake-q3e11-visible-parts-62'/'frozen'));sys.path[:0]=[str(S),str(E)]
from donor_probe import patch_assets,mesh_data
from render_views import Camera,raster,clay
from strict_crossing_gate import exact
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def union(n,pairs):
 u=np.arange(n)
 def find(a):
  while a!=u[a]:u[a]=u[u[a]];a=u[a]
  return a
 for a,b in pairs:
  a,b=find(a),find(b)
  if a!=b:u[b]=a
 return np.array([find(i)for i in range(n)])
raw=patch_assets()[0]['PC_akane.fbx'];assert hashlib.sha256(raw).hexdigest()=='6dc8bfd74835e482f625a6a27843d2780a898153fef5a0a51de060bfe476e926'
m=mesh_data(raw)['C_sandal'];p=m['P'];tr=m['T'];w=union(len(p),cKDTree(p).query_pairs(1e-7,output_type='ndarray'));tw=w[tr];l=union(len(p),np.concatenate([tw[:,[0,1]],tw[:,[1,2]],tw[:,[2,0]]]))[tw[:,0]]
q=np.flatnonzero(l==l[336]);assert len(q)==300 and int(q.min())==336;qset=set(q)
edges=collections.defaultdict(list);adj=collections.defaultdict(set);polys={};ti=0
for i,f in enumerate(m['F']):
 ii=list(range(ti,ti+len(f)-2));ti+=len(f)-2
 if not all(j in qset for j in ii):continue
 assert len(f)==4;Q=w[f].tolist();polys[i]=(Q,ii)
 for a,b in zip(Q,np.roll(Q,-1)):edges[tuple(sorted((int(a),int(b))))].append(i);adj[a].add(b);adj[b].add(a)
assert len(polys)==150 and len([a for a,b in adj.items()if len(b)==3])==8
def path(a,b):
 C=[a,b]
 while len(adj[b])==4:
  near=set()
  for fi in edges[tuple(sorted((a,b)))]:
   f=polys[fi][0];j=f.index(b);x=f[(j-1)%4];y=f[(j+1)%4];near.add(y if x==a else x)
  c=list(adj[b]-near-{a});assert len(c)==1;c=c[0];assert c not in C;C.append(c);a,b=b,c
 return C
p0=[path(126,a)for a in sorted(adj[126])];row=next(z for z in p0 if z[-1]==128);side=next(z for z in p0 if z[-1]==1240);assert len(row)==19 and len(side)==4
rows=[row];used=set();faces=[]
for k in range(7):
 nxt=[None]*len(row);fs=[]
 for j,(a,b)in enumerate(zip(row,row[1:])):
  cand=[]
  for fi in edges[tuple(sorted((a,b)))]:
   if fi in used:continue
   f=polys[fi][0]
   def other(x,y):
    j=f.index(x);L=f[(j-1)%4];R=f[(j+1)%4];return R if L==y else L
   aa,bb=other(a,b),other(b,a)
   if k==0 and j==0 and aa!=side[1]:continue
   if nxt[j]is not None and nxt[j]!=aa:continue
   cand.append((aa,bb,fi))
  assert len(cand)==1,(k,j,cand)
  aa,bb,fi=cand[0];nxt[j]=aa;nxt[j+1]=bb;fs.append(fi)
 used.update(fs);faces.extend(fs);row=nxt;rows.append(row)
grid=np.array(rows);assert grid.shape==(8,19) and len(np.unique(grid))==152 and len(used)==126
V=p[grid.ravel()];mapping={int(g):i for i,g in enumerate(grid.ravel())};ids=np.array([j for i in faces for j in polys[i][1]]);F=np.array([[mapping[int(k)]for k in t]for t in w[tr[ids]]],np.int32);assert len(F)==252
omit=sorted(set(polys)-used);oi=np.array([j for i in omit for j in polys[i][1]]);context=np.array([[mapping[int(k)]for k in t]for t in w[tr[oi]]],np.int32);assert len(context)==48
assert np.max(np.linalg.norm(V[F]-p[tr[ids]],axis=2))<=1.1e-7
e=collections.Counter(tuple(sorted((int(a),int(b))))for t in F for a,b in zip(t,np.roll(t,-1)));b=np.array([v for v,n in e.items()if n==1]);bd=collections.Counter(b.ravel());assert all(n==2 for n in bd.values())and len(set(union(len(V),b)[list(bd)]))==1 and max(e.values())<=2 and len(V)-len(e)+len(F)==1
A=np.linalg.norm(np.cross(V[F][:,1]-V[F][:,0],V[F][:,2]-V[F][:,0]),axis=1)/2;assert A.min()>1e-14 and len(exact(V,F,np.ones(len(F),bool)))==0
full=np.vstack([F,context]);full_crossings=len(exact(V,full,np.ones(len(full),bool)))
center=(V.min(0)+V.max(0))/2;span=float(np.linalg.norm(np.ptp(V,axis=0))*1.05);N=512
train=[(0,0),(90,0),(180,0),(-90,0),(45,25),(-45,-25),(135,25),(-135,-25)];held=[(22.5,0),(-22.5,0),(67.5,0),(-67.5,0),(112.5,0),(-112.5,0),(157.5,0),(-157.5,0),(0,35),(90,-35),(180,25)]
P=H/'private';P.mkdir(mode=0o700);O=H/'observed';O.mkdir(mode=0o700)
np.savez_compressed(P/'actual-native-grid.npz',vertices=V,faces=F,original_vertex_weld_ids=grid,original_quad_ordinals=np.array(faces),original_triangle_ordinals=ids,omitted_context_faces=context,omitted_context_triangle_ordinals=oi,native_boundary_nodes=np.array(sorted(bd)))
mark_ids=[(r,c)for r in(0,2,3,4,5,7)for c in range(0,19,2)]
obs={f'{r}:{c}':{'row':r,'col':c,'views':[]}for r,c in mark_ids};cams=[];masks=[];panel=Image.new('RGB',(1415,735),'#f5f3ee');dr=ImageDraw.Draw(panel);font='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';ft=ImageFont.truetype(font,17);sm=ImageFont.truetype(font,13);dr.text((10,7),'Actual native CC0 wrap strap | same eight source-assisted visible grid marks for both fits',font=ft,fill='#263d52')
for j,(yaw,pit)in enumerate(train):
 cam=Camera(center,span,yaw,pit,(N,N));xyz=cam(V);hit,_,near=raster(xyz,F,cam.size,one_sided=False);m=hit>=0;assert m.sum()>=150 and not np.r_[m[:2].ravel(),m[-2:].ravel(),m[:,:2].ravel(),m[:,-2:].ravel()].any()
 cams.append(cam.describe());masks.append(m);im=Image.fromarray(clay(V,F,hit,cam));d=ImageDraw.Draw(im);visible=0;slack=2.5*span/N
 for r,c in mark_ids:
  i=r*19+c;px,py,z=xyz[i];x,y=int(np.floor(px)),int(np.floor(py));assert 0<=x<N and 0<=y<N
  incident=np.flatnonzero(np.any(F==i,axis=1));win=hit[max(0,y-2):min(N,y+3),max(0,x-2):min(N,x+3)];nz=near[max(0,y-2):min(N,y+3),max(0,x-2):min(N,x+3)]
  if not np.any(np.isin(win,incident)&(abs(nz-z)<=slack)):continue
  if hit[y,x]>=0 and near[y,x]>z+slack:continue
  obs[f'{r}:{c}']['views'].append({'view':j,'pixel_xy_center':[float(x+.5),float(y+.5)]});visible+=1;co='#ff5722'if r in(3,4)else'#1574b6';d.ellipse((x-3,y-3,x+3,y+3),fill=co)
 pos=(10+(j%4)*350,42+(j//4)*343);dr.text((pos[0],pos[1]-17),f'{yaw:g}°/{pit:g}° • {visible} visible shared IDs',font=sm,fill='#263d52');panel.paste(im.resize((334,326),Image.Resampling.LANCZOS),pos)
np.savez_compressed(O/'train-mask.npz',masks=np.array(masks));(O/'camera.json').write_text(json.dumps({'train_cameras':cams,'held_spec_only':held,'picture_span_m':span,'normalized_coordinate_center':'camera target','train_mask_sha256':sha(O/'train-mask.npz')},indent=2,sort_keys=True)+'\n')
(O/'marks.json').write_text(json.dumps({'schema':'Q9-e21-visible-2D-oracle-grid-IDs','marks':[obs[k]for k in obs],'shared_crease_row_labels':[3,4],'source_geometry_not_provided':True,'all_coordinates_quantized_pixel_centers':True},indent=2,sort_keys=True)+'\n')
panel.save(O/'actual-observed-marks.jpg',quality=94,optimize=True)
rec={'source':'Akane original CC0 native C_sandal face336 separate curved wrap component, selected genuine 3-side original quad strip','source_FBX_sha256':hashlib.sha256(raw).hexdigest(),'actual_grid_sha256':sha(P/'actual-native-grid.npz'),'native_grid_shape':[8,19],'actual_quad_count':len(faces),'actual_T':len(F),'actual_weld_vertex_count':len(V),'actual_boundary_edges':len(b),'actual_boundary_cycles':1,'actual_euler':1,'actual_strict_crossing_pairs':0,'actual_full_native_crossing_pairs':full_crossings,'omitted_context_T':len(context),'actual_nondegenerate':True,'actual_source_extent_m':float(np.ptp(V,0).max()),'bbox_extent_mm':(np.ptp(V,axis=0)*1000).tolist(),'same_exact_source_2D_observations_only':True,'native_held_not_rendered':True,'marks_sha256':sha(O/'marks.json'),'camera_sha256':sha(O/'camera.json'),'train_mask_sha256':sha(O/'train-mask.npz'),'actual_observation_figure_sha256':sha(O/'actual-observed-marks.jpg')}
(P/'source-map.json').write_text(json.dumps(rec,indent=2,sort_keys=True)+'\n')
print('actual native source',rec['actual_T'],'source map',sha(P/'source-map.json'),'per-planned mark view counts:',[len(o['views'])for o in obs.values()])
