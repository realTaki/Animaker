from pathlib import Path
import os
import sys,json
import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
from scipy import ndimage
from PIL import Image,ImageDraw,ImageFont
R=Path(os.environ['ANIMAKE_REPO']).resolve();sys.path.insert(0,str(R/'base/qa'));from render_views import Camera,raster,clay
PRE=Path(os.environ['ANIMAKE_E6_PRIVATE_RUN']).resolve();z=np.load(PRE/'private-native.npz');sel=np.load(PRE/'private-patch-selection.npz');q=json.load(open(PRE/'train/packet.json'));cfg=q['camera'];S=cfg['S'];p=z['p19_1'];full=z['f19_1'];F=sel['patch_local_faces'];U=sel['vertices'];free=sel['free_ids'];P=p[U];B=sel['boundary_ids'];ed=np.stack((F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]),axis=1).reshape(-1,2);ed.sort(1);E,N=np.unique(ed,axis=0,return_counts=True);n,l=connected_components(coo_matrix((np.ones(len(E)),tuple(E.T)),shape=(len(P),len(P))).tocsr(),directed=False)
base={f'm{k}':(z[f'p{k}'],z[f'f{k}'])for k in [0,1,7,8,20,22,23,24,25,26,27,29,30]};other={f'h{i}':(z[f'p19_{i}'],z[f'f19_{i}'])for i in range(2,9)};brows={f'b{i}':(z[f'p28_{i}'],z[f'f28_{i}'])for i in (1,2)};ch=np.isin(np.arange(len(full)),sel['face_ids']);fixed={**base,**other,**brows,'fixed_h1':(p,full[~ch])}
def composite(c,parts):
 pp=[];ff=[];ran={};start=0;off=0
 for k,(v,f)in parts.items():pp.append(v);ff.append(f+off);ran[k]=(start,start+len(f));off+=len(v);start+=len(f)
 pp=np.vstack(pp);ff=np.vstack(ff);h,_,near=raster(c(pp),ff,c.size,False);mask={k:(h>=a)&(h<b)for k,(a,b)in ran.items()};return mask,near,clay(pp,ff,h,c)
palette=np.array([[0,0,0],[220,100,75],[74,173,212],[99,181,98],[186,98,191]],dtype='u1')
fig=Image.new('RGB',(3*380,4*330+80),(246,243,238));g=ImageDraw.Draw(fig);font=lambda s:ImageFont.load_default(size=s);g.text((8,6),'PRIVATE | actual near-brow local chart qualification',font=font(22),fill='#223949');g.text((8,38),'Only original training views: visible part labels (oracle local physical chart; not semantic hair locks)',font=font(14),fill='#223949')
comp=[];rows=[]
for i in range(n):
 edge=E[(N==1)&(l[E[:,0]]==i)];b=np.unique(edge);nb,bl=connected_components(coo_matrix((np.ones(len(edge)),tuple(np.searchsorted(b,edge).T)),shape=(len(b),len(b))).tocsr(),directed=False)
 comp.append({'component':i+1,'faces':int((l[F[:,0]]==i).sum()),'vertices':int((l==i).sum()),'free_vertices':int(np.isin(U[l==i],free).sum()),'boundary_vertices':len(b),'boundary_loops':nb,'euler':int((l==i).sum()-sum(l[E[:,0]]==i)+(l[F[:,0]]==i).sum()),'boundary_degrees':np.unique(np.bincount(np.searchsorted(b,edge).ravel(),minlength=len(b))).tolist()})
for j,yaw in enumerate((180,135,90)):
 c=Camera(cfg['center_m'],cfg['span_m'],yaw,0,size=(S,S));ctx,dep,im0=composite(c,fixed);hit,bary,n2=raster(c(P),F,c.size,False);owner=np.zeros(hit.shape,'u1');valid=(hit>=0)&(n2>dep);owner[valid]=l[F[hit[valid],0]]+1;full_ctx,_,im=composite(c,{**fixed,'target':(P,F)});paint=im.copy();paint[valid]=(paint[valid]*.35+palette[owner[valid]]*.65).astype('u1')
 row={'yaw':yaw,'components':[]}
 for i in range(n):
  v=owner==i+1
  iso=(hit>=0)&(l[F[np.maximum(hit,0),0]]==i)
  vi=np.flatnonzero(v.any(1));cuts=[np.count_nonzero(np.diff(np.where(v[y])[0])>1)+1 for y in vi];lab,nc=ndimage.label(v);sizes=np.bincount(lab.ravel())[1:];largest=max(sizes,default=0)
  # Interior of visible component only, no source true patch normals or depth as observable; nearest pixel gives silhouette profile but not material correspondence.
  runs=int(np.sum(np.array(cuts)==1));coverage=float(v.sum()/iso.sum())if iso.any()else 0
  row['components'].append({'component':i+1,'visible_pixels':int(v.sum()),'group_isolated_frontmost_pixels':int(iso.sum()),'visible_fraction_of_group_frontmost':coverage,'visible_rows':len(vi),'single_run_rows':runs,'connected_pixel_islands':int(nc),'largest_visible_island_fraction':float(largest/v.sum())if v.any()else None,'actual_y_span_px':int(vi[-1]-vi[0]+1)if len(vi)else 0})
  for gidx,(x,title)in enumerate([(paint,'full charts'),(np.where(v[...,None],palette[i+1],np.array([251,249,244],dtype='u1')),'isolated visible')]):
   if gidx==0 and i>0:continue
  crop=(S//2-100,S//2-50,S//2+210,S//2+180)
 # source right-brow visible overlay and 4 row chart masks
 for i in range(n):
  v=owner==i+1;img=im.copy();img[v]=(img[v]*.3+palette[i+1]*.7).astype('u1');crop=(S//2-80,S//2-25,S//2+210,S//2+175);tile=Image.fromarray(img).crop(crop).resize((360,250));fig.paste(tile,(j*380+10,i*330+79));g.text((j*380+10,i*330+63),f'yaw {yaw}°, chart {i+1}',font=font(13),fill='#21394c')
 np.savez_compressed(f'private-visible-{yaw}.npz',owner=owner,clay=im);rows.append(row)
fig.save('private-ridge-source-board.jpg',quality=92)
d={'scope':'Actual visible patch chart raster on original e6 source only, no new held or fit. Chart IDs are oracle topological components, not actual separate semantic locks.','charts':comp,'views':rows}
Path('qualification.json').write_text(json.dumps(d,indent=2))
print(json.dumps(d,indent=2))
