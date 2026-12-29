"""Actual native shared root support/visibility scout, no inferred root placement."""
from pathlib import Path
import numpy as np,json,hashlib,sys
from PIL import Image,ImageDraw,ImageFont
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
D=Path(__file__).resolve().parent;qa=Path(__import__('os').environ['ANIMAKE_QA']);sys.path.insert(0,str(qa));from posed_glb import PosedGLB;from render_views import Camera,raster,clay
from surface_metrics import dist_vec
src=Path(__import__('os').environ['ANIMAKE_AKANE_VRM']);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();assert sha(src)=='68e1b0b1393af9010762dcea2aaa037a92cc4bb6e1c501b8929e45aa99db4409';m=PosedGLB(src);parts={p.name:p for p in m.parts()}
q=np.load(__import__('os').environ['ANIMAKE_NATIVE_HAIR_NPZ']);P=q['P'];F=q['F'];L=q['physical_label'];v,idx,iv=np.unique(q['original_P'],axis=0,return_index=True,return_inverse=True);Q=P[idx]
# Actual source shared root hypothesis: known physical weld shared across 7 independently edge-closed front leaves.
ff=iv[F[L==1]];E=np.sort(np.stack([ff[:,[0,1]],ff[:,[1,2]],ff[:,[2,0]]],axis=1).reshape(-1,2),axis=1);e,j,c=np.unique(E,axis=0,return_inverse=True,return_counts=True);own=np.repeat(np.arange(len(ff)),3);i=np.argsort(j,kind='stable');jj=j[i];oo=own[i];pa=np.c_[oo[:-1],oo[1:]][jj[:-1]==jj[1:]];n,l=connected_components(coo_matrix((np.ones(len(pa)),tuple(pa.T)),shape=(len(ff),len(ff))).tocsr(),directed=False);uniq=[np.unique(ff[l==k])for k in range(n)]
cnt=np.zeros(len(v),int)
for x in uniq:cnt[x]+=1
common=np.where(cnt==n)[0];assert n==7 and len(common)==1;point=Q[common[0]]
# Native actual head/body shell candidates near actual crown, no invented support mesh. Two materials name body.
Pbody=np.vstack([parts['Body/0'].points,parts['Body/2'].points]);Fbody=np.vstack([parts['Body/0'].triangles,parts['Body/2'].triangles+len(parts['Body/0'].points)]);tri=Pbody[Fbody];d=dist_vec(point,tri);order=np.argsort(d)[:4]
print('shared root source',len(common),'root on',n,'closed leaves; actual nearest body distances mm',np.sqrt(d[order])*1000)
# Full actual scene source visibility: known source hair/root point projected into real camera, only claim actual near pixel if both nearest point depth and true pixel location pass.
p=[];f=[];off=0
for z in parts.values():p.append(z.points);f.append(z.triangles+off);off+=len(z.points)
pp=np.vstack(p);gf=np.vstack(f)
center=np.asarray([point[0],point[1]-.09,point[2]]);span=.31;S=512;pix=span/S;res=[];boards=[];bodyViews=[]
for yaw,pitch in [(0,0),(45,0),(90,0),(135,0),(180,0),(225,0),(270,0),(315,0),(0,30),(90,30),(180,30),(270,30),(0,65),(180,65)]:
 c=Camera(center,span,yaw,pitch,size=(S,S));h,_,de=raster(c(pp),gf,c.size,False);hb,_,db=raster(c(Pbody),Fbody,c.size,False);x,y,z=c(point[None,:])[0];xy=(int(np.floor(x)),int(np.floor(y)));ix,iy=xy;s=[]
 for xx in range(max(0,ix-2),min(S,ix+3)):
  for yy in range(max(0,iy-2),min(S,iy+3)):
   if h[yy,xx]<0:continue
   r=np.hypot(xx+.5-x,yy+.5-y);delta=abs(de[yy,xx]-z)
   if r<=np.sqrt(2):s.append((delta,r,xx,yy))
 vis=bool(s and min(s)[0]<=2*pix);pixel=[min(s)[2],min(s)[3]]if vis else None
 # actual bald body z-buffer at exactly projected ray pixel; if no intersect, root projection outside scalp/head hull.
 hit=(0<=ix<S and 0<=iy<S and hb[iy,ix]>=0);depthdiff=float((z-db[iy,ix])*1000)if hit else None
 res.append({'yaw_pitch':[yaw,pitch],'root_actual_source_visible':vis,'known_body_ray_intersects':bool(hit),'source_root_to_body_visible_ray_depth_difference_mm':depthdiff})
 if yaw in [0,90,180,270]and pitch in [0,30]:
  im=Image.fromarray(clay(pp,gf,h,c));dr=ImageDraw.Draw(im);dr.ellipse((x-4,y-4,x+4,y+4),outline='#ffdb59',width=2);body=Image.fromarray(clay(Pbody,Fbody,hb,c));dd=ImageDraw.Draw(body);dd.ellipse((x-4,y-4,x+4,y+4),outline='#cd1e57',width=2);boards.append((yaw,pitch,im,body,vis,hit))
bo=Image.new('RGB',(4*340,4*365+48),(243,240,235));dr=ImageDraw.Draw(bo);ft=lambda n:ImageFont.load_default(size=n);dr.text((8,7),'Actual Akane front shared crown root | actual source + known bald native support projection',font=ft(22),fill='#243847')
for i,(yaw,pitch,im,body,vv,hh)in enumerate(boards):
 a=i%2;b=i//2
 for j,z in enumerate([im,body]):z.thumbnail((340,340));bo.paste(z,(340*(a*2+j),48+b*365+25))
 dr.text((a*680+5,48+b*365+5),f'yaw{yaw} pitch{pitch} | actual visible {vv} | scalp/body ray {hh}',font=ft(14),fill='#243847')
bo.save('private-root-support-board.jpg',quality=89);out={'source_sha256':sha(src),'actual_shared_root_native_edge_components':n,'actual_shared_common_root_vertices':len(common),'actual_root_min_distance_to_known_native_body_surface_mm':float(np.sqrt(d.min())*1000),'root_visibility_and_body_ray':res,'actual_visible_views':sum(x['root_actual_source_visible']for x in res),'actual_body_intersected_views':sum(x['known_body_ray_intersects']for x in res),'visible_and_actual_body_ray_intersection':sum(x['root_actual_source_visible']and x['known_body_ray_intersects']for x in res)}
Path('source-scout.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
