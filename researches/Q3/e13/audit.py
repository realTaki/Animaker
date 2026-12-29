from pathlib import Path
import sys,hashlib,json,collections,itertools,os
import numpy as np
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw,ImageFont
H=Path(__file__).resolve().parent;repo=Path(os.environ['ANIMAKE_REPO']).resolve(strict=True)
sys.path[:0]=[str(H/'frozen'),str(H)]
from posed_glb import PosedGLB
from render_views import Camera,raster,clay,visible_edges
from donor_probe import patch_assets,mesh_data
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def union(n,pairs):
 u=np.arange(n)
 def find(x):
  while x!=u[x]:u[x]=u[u[x]];x=u[x]
  return x
 for a,b in pairs:
  a,b=find(a),find(b)
  if a!=b:u[b]=a
 return np.array([find(i) for i in range(n)])
def dense(v):
 _,d=np.unique(v,return_inverse=True);return d
def edge_groups(T,extra=None):
 tab=collections.defaultdict(list)
 for i,f in enumerate(T):
  for j in range(3):
   a,b=f[j],f[(j+1)%3]
   k=tuple(sorted((int(a),int(b)))) if extra is None else extra(i,j,a,b)
   tab[k].append(i)
 labels=dense(union(len(T),( (xs[0],q) for xs in tab.values() for q in xs[1:] )))
 return labels,tab
def vertex_groups(T,V):
 pairs=np.concatenate([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]],axis=0);u=union(V,pairs);return dense(u[T[:,0]])
def uv_key(uv):
 if uv is None:return None
 return np.rint(uv*1e6).astype(np.int64)
def audit_part(P,T,U,raw_original_faces=None):
 assert U.shape==(len(T),3,2)
 W=dense(union(len(P),cKDTree(P).query_pairs(1e-7,output_type='ndarray')))
 Tw=W[T];rv=vertex_groups(T,len(P));re,redges=edge_groups(T);wv=vertex_groups(Tw,int(W.max()+1));we,wedges=edge_groups(Tw)
 K=uv_key(U)
 def uv_edge(i,j,a,b):
  x,y=tuple(K[i,j]),tuple(K[i,(j+1)%3]);return tuple(sorted(((int(a),x),(int(b),y))))
 ue,uedges=edge_groups(Tw,uv_edge)
 # Analyze physical adjacency between raw/UV islands without calling them authored strips.
 seam=collections.defaultdict(list);rawjoin=collections.defaultdict(list);physical_edge_uv={}
 for i,f in enumerate(Tw):
  for j in range(3):
   a,b=int(f[j]),int(f[(j+1)%3]);yy=tuple(sorted((a,b)));uv=uv_edge(i,j,a,b)
   physical_edge_uv.setdefault(yy,[]).append((i,uv,P[T[i,j]],P[T[i,(j+1)%3]]))
 for k,xs in physical_edge_uv.items():
  if len(xs)!=2:continue
  (a,ua,pa,pb),(b,ub,_,_)=xs
  assert wv[a]==wv[b]
  if ue[a]!=ue[b] and ua!=ub:seam[tuple(sorted((int(ue[a]),int(ue[b]))))].append((pa,pb))
  if re[a]!=re[b]:rawjoin[tuple(sorted((int(re[a]),int(re[b]))))].append((pa,pb))
 def seam_report(tab):
  out=[]
  for (a,b),ps in sorted(tab.items()):
   q=np.asarray(ps);out.append({'chart_ids':[a+1,b+1],'edge_count':len(ps),'total_length_m':float(np.linalg.norm(q[:,0]-q[:,1],axis=1).sum()),'min_world_y':float(q[:,:,1].min()),'max_world_y':float(q[:,:,1].max()),'vertical_span_m':float(q[:,:,1].max()-q[:,:,1].min())})
  return out
 def chart_records(lab):
  out=[]
  for i in np.unique(lab):
   fi=np.flatnonzero(lab==i);tri=T[fi];Q=P[np.unique(tri)];U0=U[fi];W0=Tw[fi];E=collections.Counter(tuple(sorted((int(a),int(b)))) for t in W0 for a,b in zip(t,np.roll(t,-1)))
   rawE=collections.Counter(tuple(sorted((int(a),int(b)))) for t in tri for a,b in zip(t,np.roll(t,-1)))
   uv_area=.5*np.abs((U0[:,1,0]-U0[:,0,0])*(U0[:,2,1]-U0[:,0,1])-(U0[:,1,1]-U0[:,0,1])*(U0[:,2,0]-U0[:,0,0]))
   bnd=[k for k,n in rawE.items() if n==1];bs=collections.Counter(v for en in bnd for v in en)
   # A regular closed boundary cycle requires valence2 throughout plus one connected boundary.
   cyc=False;bloops=0
   if bnd:
    v=np.unique(bnd);d=union(len(P),bnd);bloops=len(np.unique(d[v]));cyc=all(x==2 for x in bs.values()) and bloops==1
   out.append({'id':int(i+1),'triangles':len(fi),'raw_vertices':len(np.unique(tri)),'position_vertices':len(np.unique(W0)),'mass_id':int(wv[fi[0]]+1),'all_mass_ids':sorted((np.unique(wv[fi])+1).tolist()),'raw_boundary_edges':sum(v==1 for v in rawE.values()),'physical_boundary_edges':sum(v==1 for v in E.values()),'single_closed_raw_boundary':bool(cyc),'raw_boundary_components':bloops,'raw_euler':len(np.unique(tri))-len(rawE)+len(fi),'world_extent_xyz_m':np.ptp(Q,axis=0).tolist(),'world_min_xyz_m':Q.min(0).tolist(),'world_max_xyz_m':Q.max(0).tolist(),'UV_bbox':np.stack([U0.min((0,1)),U0.max((0,1))]).tolist(),'UV_tri_area_sum':float(uv_area.sum())})
  return out
 rec={'triangles':len(T),'raw_vertices':len(np.unique(T)),'welded_vertices':len(np.unique(Tw)),'raw_vertex_masses':int(rv.max()+1),'raw_edge_islands':int(re.max()+1),'position_vertex_masses':int(wv.max()+1),'position_edge_islands':int(we.max()+1),'uv_continuous_edge_charts':int(ue.max()+1),'raw_boundary_edges':sum(len(x)==1 for x in redges.values()),'welded_boundary_edges':sum(len(x)==1 for x in wedges.values()),'uv_seam_joins':seam_report(seam),'raw_edge_island_position_joins':seam_report(rawjoin),'raw_edge_chart_records':chart_records(re),'uv_chart_records':chart_records(ue),'physical_mass_records':chart_records(wv),'physical_edge_records':chart_records(we)}
 return rec,(rv,re,wv,we,ue)
# Use exact earlier actual GirlA source; independently isolate six upper components plus crown.
source=Path(os.environ['ANIMAKE_GIRLA_VRM']).resolve(strict=True);assert sha(source)=='3e8227dc015855987713dda4cac03ef842a403b700d86ac8c3cedd13738a24f2'
M=PosedGLB(source);allparts={p.name:p for p in M.parts()};primitive={label:pr for _,_,label,pr in M.surfaces()}
gP=[];gT=[];gU=[];gcomp=[];offset=0
for name in ('other/3','kemomimi/0'):
 p=allparts[name];pr=primitive[name];raw_uv=M.array(pr['attributes']['TEXCOORD_0'])
 uses=np.unique(p.triangles);ix=np.full(len(p.points),-1);ix[uses]=np.arange(len(uses));P=p.points[uses];T=ix[p.triangles];U=raw_uv[uses][T]
 W=dense(union(len(P),cKDTree(P).query_pairs(1e-7,output_type='ndarray')));group=vertex_groups(W[T],int(W.max()+1))
 for g in np.unique(group):
  f=np.flatnonzero(group==g);n=len(f);y=P[T[f]][:,:,1].min()
  take=(name=='other/3' and (n in (875,846,450,44) or n==48 and y>.9)) or name=='kemomimi/0' and n==34
  if take:
   used=np.unique(T[f]);map_=np.full(len(P),-1);map_[used]=np.arange(len(used));q=P[used]*np.array([-1,1,-1]);gP.append(q);gT.append(map_[T[f]]+offset);gU.append(U[f]);gcomp.append({'primitive':name,'T':n});offset+=len(q)
P=np.vstack(gP);T=np.concatenate(gT);U=np.concatenate(gU);assert len(T)==2345
girl,labels=audit_part(P,T,U);girl.update(source_sha256=sha(source),source_license='CC0 catalog',source_catalog='https://hub.vroid.com/en/characters/5271108759876567944/models/6364672505953706157',selected_components=gcomp)
# Actual native authoring FBX for Akane (licensed CC0 patch, not rendered donor texture).
assets,_=patch_assets();raw=assets['PC_akane.fbx'];rawsha=hashlib.sha256(raw).hexdigest();G=mesh_data(raw);names=('Hair_ahoge','Hair_front','Hair_side','Hair_back');assert all(k in G for k in names)
aP=[];aT=[];aU=[];offset=0;ac={}
for name in names:
 x=G[name];p=x['P'];t=x['T'];u=x['TU'];assert len(t)==len(u)
 r,L=audit_part(p,t,u);r['authored_polygon_counts']={str(k):int(v) for k,v in collections.Counter(map(len,x['F'])).items()};ac[name]=r
 aP.append(p);aT.append(t+offset);aU.append(u);offset+=len(p)
AP=np.vstack(aP);AT=np.concatenate(aT);AU=np.concatenate(aU);assert len(AT)==9647
ak,al=audit_part(AP,AT,AU);ak.update(source_fbx_sha256=rawsha,source_license='CC0 creator original asset; no shader/SDK',source_catalog='https://booth.pm/ja/items/8861598',native_named_hair_meshes=ac)
# Actual source-visible charts with fixed six views plus held elevations. Labels derived from actual source triangle identity only.
def palette(n):
 import colorsys
 return np.array([[int(c*255) for c in colorsys.hsv_to_rgb((i*.61803398875+.11)%1,.58,.93)] for i in range(n)],np.uint8)
def render(P,T,L,y,p=0,S=310,wire=False):
 ext=np.ptp(P[np.unique(T)],axis=0);tar=(P[np.unique(T)].min(0)+P[np.unique(T)].max(0))/2;cam=Camera(tar,float(ext.max())*1.25,y,p,(S,S));X=cam(P)
 hit,bar,d=raster(X,T,cam.size,one_sided=False);m=hit>=0;img=clay(P,T,hit,cam)
 if L is not None:
  cols=palette(int(L.max())+1);shade=img[:,:,0]/226;img[m]=(cols[L[hit[m]]]*np.maximum(shade[m,None],.50)).astype(np.uint8)
 if wire:
  img[visible_edges(X,T,d,cam.span*.0009)]=[50,58,64]
 return Image.fromarray(img),np.bincount(L[hit[m]],minlength=int(L.max())+1) if L is not None else None
def visible_record(P,T,L):
 cams=[(0,0),(45,0),(90,0),(-45,0),(-90,0),(180,0),(22.5,0),(0,25),(-67.5,-20)]
 v=[]
 for y,p in cams:
  _,count=render(P,T,L,y,p,310)
  v.append({'yaw':y,'pitch':p,'visible_pixels_per_id':count.tolist()})
 return v
girl['raw_edge_island_visibility']=visible_record(P,T,labels[1]);girl['physics_mass_visibility']=visible_record(P,T,labels[2]);ak['native_mass_visibility']=visible_record(AP,AT,al[2])
res={'schema':'animake-Q3-e13-native-strip-observational-v1','girlA':girl,'akane':ak,'scope':'Raw index or UV chart pieces, exact-position physically connected masses and original named objects not interchangeable; no forced inference of authored visual locks.'}
(H/'result.json').write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
S=310;gap=17;top=74;cams=[(0,0),(45,0),(90,0),(180,0)];rows=[('GirlA native clay + visible wire',P,T,None,True),('GirlA 30 raw edge islands (not physical strips)',P,T,labels[1],True),('GirlA welded physical masses',P,T,labels[2],False),('Akane original physical components',AP,AT,al[2],True)]
W=(S+gap)*4+gap;Hp=top+len(rows)*(S+28)+25
board=Image.new('RGB',(W,Hp),'#f5f3ee');d=ImageDraw.Draw(board);f='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';F=ImageFont.truetype(f,24);sm=ImageFont.truetype(f,17)
d.text((gap,10),'Q3/e13 — original source hair topology and recoverable components',font=F,fill='#253d52');d.text((gap,43),'Actual original geometry, fixed native-camera framing. Colors are source connectivity/UV groups, not guessed art strands.',font=sm,fill='#38586f')
for i,(name,p,t,l,w) in enumerate(rows):
 y0=top+i*(S+28);d.text((gap,y0),name,font=sm,fill='#253d52')
 for j,(yaw,pitch) in enumerate(cams):
  x=gap+j*(S+gap);a,_=render(p,t,l,yaw,pitch,S,w);board.paste(a,(x,y0+24));d.text((x+2,y0+25),f'{yaw}°',font=sm,fill='#253d52')
board.save(H/'actual-source-topology.jpg',quality=94,optimize=True)
print('GirlA', {k:girl[k] for k in ('triangles','raw_vertex_masses','raw_edge_islands','position_vertex_masses','position_edge_islands','uv_continuous_edge_charts','raw_boundary_edges','welded_boundary_edges')})
for c in girl['physical_mass_records']:
 n=c['id'];charts=[x for x in girl['raw_edge_chart_records'] if x['mass_id']==n];uv=[x for x in girl['uv_chart_records'] if x['mass_id']==n];print('Girl mass',n,c['triangles'],'raw',[(x['id'],x['triangles'],round(x['world_extent_xyz_m'][1],4),x['single_closed_raw_boundary'],x['raw_euler']) for x in charts],'uv',len(uv))
print('Girl seam joins',girl['raw_edge_island_position_joins'])
print('Akane', {k:ak[k] for k in ('triangles','raw_vertex_masses','raw_edge_islands','position_vertex_masses','position_edge_islands','uv_continuous_edge_charts','raw_boundary_edges','welded_boundary_edges')})
for k,r in ac.items():print(k,'T',r['triangles'],'raw',r['raw_vertex_masses'],'weld V',r['position_vertex_masses'],'edge',r['position_edge_islands'],'UV',r['uv_continuous_edge_charts'],'masses',[(x['id'],x['triangles'],round(x['world_extent_xyz_m'][1],3),x['raw_boundary_edges']) for x in r['physical_mass_records']])
print('result_sha',sha(H/'result.json'),'board_sha',sha(H/'actual-source-topology.jpg'))
