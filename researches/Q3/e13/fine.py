from pathlib import Path
H=Path(__file__).resolve().parent
ns={'__file__':str(H/'audit.py')};src=(H/'audit.py').read_text();exec(compile(src.split('# Actual source-visible charts')[0],str(H/'audit.py'),'exec'),ns)
# Import only functions defined after source-visible marker (no original artifact mutation).
pre=src.split('# Actual source-visible charts')[1].split("girl['raw_edge_island_visibility']")[0];exec(compile(pre[pre.index('def palette'):],str(H/'audit.py'),'exec'),ns)
import numpy as np, collections,itertools,json,hashlib
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw,ImageFont
P,T,U,L,G,AP,AT,AL=[ns[k] for k in ('P','T','U','labels','G','AP','AT','al')]
union,dense,edge_groups,vertex_groups,audit_part,render,visible_record=[ns[k] for k in ('union','dense','edge_groups','vertex_groups','audit_part','render','visible_record')]
sha=ns['sha'];W=dense(union(len(P),cKDTree(P).query_pairs(1e-7,output_type='ndarray')));TW=W[T]
WP=np.asarray([P[np.flatnonzero(W==k)[0]] for k in range(W.max()+1)])
girl={}
# All equal-count paired charts hypothesized from prior actual audit; verify rather than assume.
def near(a,b):
 d1=cKDTree(b).query(a)[0];d2=cKDTree(a).query(b)[0];d=np.r_[d1,d2]
 return {'median_mm':float(np.median(d)*1000),'p95_mm':float(np.percentile(d,95)*1000),'max_mm':float(d.max()*1000),'fraction_le_0_001mm':float(np.mean(d<=1e-6))}
paired=[]
for a,b in [(24,25),(7,15),(8,16),(9,19),(10,20),(11,18),(12,21),(13,22),(14,17)]:
 f,g=np.flatnonzero(L[1]==a-1),np.flatnonzero(L[1]==b-1);ka=set(tuple(sorted(x)) for x in TW[f]);kb=set(tuple(sorted(x)) for x in TW[g]);pa=P[np.unique(T[f])];pb=P[np.unique(T[g])]
 paired.append({'raw_ids':[a,b],'triangles':[len(f),len(g)],'identical_position_triangle_keys':len(ka&kb),'shared_position_vertices':len(set(TW[f].ravel())&set(TW[g].ravel())),'direct_nearest':near(pa,pb),'mirror_x_nearest':near(pa*np.array([-1,1,1]),pb)})
girl['paired_chart_geometry']=paired
norm=np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]]);norm/=np.maximum(np.linalg.norm(norm,axis=1,keepdims=True),1e-30)
_,edges=edge_groups(TW);ridges=[]
for c in np.unique(L[2]):
 e=[]
 for k,ff in edges.items():
  if len(ff)!=2 or not all(L[2][i]==c for i in ff):continue
  d=WP[k[1]]-WP[k[0]];length=np.linalg.norm(d);angle=np.degrees(np.arccos(np.clip(abs(np.dot(norm[ff[0]],norm[ff[1]])),0,1)))
  e.append((k,float(length),float(angle),float(abs(d[1])/max(length,1e-30))))
 r=[v for v in e if v[2]>=25 and v[3]>=.7];u=union(len(WP),[x[0] for x in r]);chains=collections.defaultdict(list)
 for x in r:chains[u[x[0][0]]].append(x)
 rec=[]
 for xx in chains.values():
  inds=np.unique([v[0] for v in xx]);rec.append({'edges':len(xx),'length_mm':sum(v[1] for v in xx)*1000,'vertical_mm':float(np.ptp(WP[inds,1])*1000),'branch_vertices':sum(v>2 for v in collections.Counter(a for x in xx for a in x[0]).values())})
 rec.sort(key=lambda x:-x['length_mm']);ridges.append({'group':int(c+1),'T':int(np.sum(L[2]==c)),'manifold_interior_edges':len(e),'angle_ge25':sum(v[2]>=25 for v in e),'angle_ge45':sum(v[2]>=45 for v in e),'ridge_longitudinal_edges':len(r),'ridge_chain_count':len(rec),'top5_chains':rec[:5]})
girl['ridge_candidates']=ridges
# Physical edge boundary cycle. Walk both exact arcs around single cycle between top and tip.
rails=[]
for c in np.unique(L[2]):
 f=np.flatnonzero(L[2]==c);tc=TW[f];v=np.unique(tc)
 if len(f)>48:continue
 E=collections.Counter(tuple(sorted((int(a),int(b)))) for t in tc for a,b in zip(t,np.roll(t,-1)));b=[k for k,n in E.items() if n==1];A=collections.defaultdict(list)
 for x,y in b:A[x].append(y);A[y].append(x)
 rec={'physical_mass_id':int(c+1),'T':len(f),'boundary_edges':len(b),'boundary_valence_hist':dict(collections.Counter(map(len,A.values()))),'rail_candidate':False}
 if A and all(len(x)==2 for x in A.values()):
  start=max(A,key=lambda i:(WP[i,1],-i));end=min(A,key=lambda i:(WP[i,1],i));walk=[]
  for nxt in A[start]:
   path=[start,nxt]
   while path[-1]!=end and len(path)<=len(A):path.append(next(x for x in A[path[-1]] if x!=path[-2]))
   walk.append(path)
  if all(x[-1]==end for x in walk) and len(set(walk[0])|set(walk[1]))==len(A) and len(set(walk[0])&set(walk[1]))==2:
   rec.update(rail_candidate=True,vertical_mm=float((WP[start,1]-WP[end,1])*1000),boundary_walk_vertex_counts=list(map(len,walk)),boundary_walk_lengths_mm=[float(np.linalg.norm(np.diff(WP[p],axis=0),axis=1).sum()*1000) for p in walk])
 rails.append(rec)
girl['boundary_rail_proxies']=rails
# Akane native Hair_front, preserve ambiguity of point attachment.
x=G['Hair_front'];p,t,u=x['P'],x['T'],x['TU'];fr,fl=audit_part(p,t,u);lab=fl[1];sets=[set(t[lab==i].ravel()) for i in np.unique(lab)];touch=[]
for i,j in itertools.combinations(range(len(sets)),2):
 s=sets[i]&sets[j]
 if not s:continue
 a,b=p[list(sets[i])],p[list(sets[j])];yp=p[list(s),1]
 frac=lambda A:np.clip((yp-A[:,1].min())/np.ptp(A[:,1]),0,1).tolist()
 touch.append({'front_edge_ids':[i+1,j+1],'shared_original_vertices':len(s),'shared_y_m':yp.tolist(),'normalized_y_0tip_1top_A':frac(a),'normalized_y_0tip_1top_B':frac(b)})
front={'original_edge_islands':fr['physical_edge_records'],'touch_pairs':touch,'original_vertex_components':fr['raw_vertex_masses'],'original_edge_components':fr['raw_edge_islands'],'welded_vertex_components':fr['position_vertex_masses'],'welded_edge_components':fr['position_edge_islands']}
# Name exact source target groups by combined source mass and original source object.
old=json.loads((H/'result.json').read_text());mass=old['akane']['physical_mass_records'];vr=old['akane']['native_mass_visibility'][:6];labels=AL[2];name_by_global={};off=0
for name in ('Hair_ahoge','Hair_front','Hair_side','Hair_back'):
 n=len(G[name]['T']);ids=np.unique(labels[off:off+n]);name_by_global.update({int(k+1):(name,i+1) for i,k in enumerate(ids)});off+=n
selected=[];neutral=[]
for q in mass:
 k=q['id'];n=q['triangles'];obj,sub=name_by_global[k];pix=[v['visible_pixels_per_id'][k-1] for v in vr];eligible=(obj=='Hair_ahoge' or (obj in ('Hair_side','Hair_back') and n>=200)) and sum(x>=200 for x in pix)>=2
 record={'global_mass_id':k,'native_mesh':obj,'native_subcomponent':sub,'triangles':n,'visible_pixels_train310':pix,'visible_views_ge200':sum(x>=200 for x in pix),'bbox_min':q['world_min_xyz_m'],'bbox_max':q['world_max_xyz_m']}
 (selected if eligible else neutral).append(record)
# Extra semantics: actual physical X centre for native relative left-right, not screen label.
center=float((AP[:,0].min()+AP[:,0].max())/2)
for q in selected+neutral:q['centroid_xyz_m']=AP[np.unique(AT[labels==q['global_mass_id']-1])].mean(0).tolist();q['centroid_x_minus_hair_center_m']=q['centroid_xyz_m'][0]-center
res={'schema':'animake-Q3-e13-source-strip-supplement-v1','base_audit_sha256':sha(H/'result.json'),'girlA':girl,'akane':{'source_sha256':old['akane']['source_fbx_sha256'],'front':front,'selected_physical_targets':selected,'neutral_residual':neutral,'hair_center_x_m':center},'scope':'Exact source edge and visibility records. Ridge/boundary-walk proxies are not authored strand identities. Front remains neutral; no fitting or image generation.'}
(H/'fine-result.json').write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
# actual named group proof: view all full hair geometry, not isolated hidden sides.
# Display neutral grey for excluded source residual; colors only in private truth figure.
from render_views import Camera,raster,clay,visible_edges
colors=np.array([[111,118,131],[215,35,45],[0,156,255],[195,0,222],[255,154,0],[0,165,113],[247,210,0],[30,42,216],[251,82,146],[0,199,194],[119,53,15],[185,249,62],[123,57,239]],np.uint8)
assert len(selected)==12
ID=np.zeros(len(AT),np.int16)
for i,q in enumerate(selected,1):ID[labels==q['global_mass_id']-1]=i
S=310;gap=15;Wb=3*(S+gap)+gap;Hb=2*(S+gap+30)+135;board=Image.new('RGB',(Wb,Hb),'#f5f3ee');D=ImageDraw.Draw(board);font='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';F=ImageFont.truetype(font,22);sm=ImageFont.truetype(font,14)
D.text((15,10),'Akane CC0 — 12 actual independently disconnected locks',font=F,fill='#22354b');D.text((15,42),'Only frontmost visible surface. Gray = ambiguous front / short residual accents. Native truth (not an ImageGen input).',font=sm,fill='#22354b')
camlist=[(0,0),(45,0),(90,0),(-45,0),(-90,0),(180,0)]
for i,(yaw,pitch) in enumerate(camlist):
 tar=(AP.min(0)+AP.max(0))/2;cam=Camera(tar,float(np.ptp(AP,axis=0).max())*1.25,yaw,pitch,(S,S));X=cam(AP);hit,bar,depth=raster(X,AT,cam.size,one_sided=False);m=hit>=0;im=clay(AP,AT,hit,cam);shade=np.maximum(im[:,:,0]/226,.50);im[m]=(colors[ID[hit[m]]]*shade[m,None]).astype(np.uint8);im[visible_edges(X,AT,depth,cam.span*.0006)]=[49,55,61]
 x0=gap+(i%3)*(S+gap);y0=70+(i//3)*(S+gap+30);D.text((x0,y0),f'{yaw:+g}°',font=sm,fill='#22354b');board.paste(Image.fromarray(im),(x0,y0+18))
for i,q in enumerate(selected,1):
 x0=15+((i-1)%6)*160;y0=Hb-45+((i-1)//6)*21;D.rectangle((x0,y0,x0+12,y0+12),fill=tuple(colors[i]));D.text((x0+16,y0),f'ID{i} {q["triangles"]}T',font=sm,fill='#22354b')
board.save(H/'akane-independent-lock-truth.jpg',quality=94,optimize=True)
print('Girl paired',[(r['raw_ids'],r['identical_position_triangle_keys'],round(r['direct_nearest']['median_mm'],4),round(r['mirror_x_nearest']['median_mm'],4),round(r['mirror_x_nearest']['p95_mm'],4)) for r in paired]);print('Girl ridges',ridges);print('Girl rails',rails)
print('Akane front',[(x['id'],x['triangles'],x['physical_boundary_edges']) for x in fr['physical_edge_records']],touch);print('SELECTED',[(x['global_mass_id'],x['native_mesh'],x['native_subcomponent'],x['triangles'],x['visible_pixels_train310'],x['centroid_xyz_m']) for x in selected]);print('neutral',[(x['global_mass_id'],x['native_mesh'],x['triangles']) for x in neutral]);print('fine sha',sha(H/'fine-result.json'),'truth board',sha(H/'akane-independent-lock-truth.jpg'))
