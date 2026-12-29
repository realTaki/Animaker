"""Actual source capture & strict real visibility qualification. Only separate known support and observed table become estimator inputs."""
from pathlib import Path
import sys,json,hashlib,time
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components,dijkstra
from PIL import Image,ImageDraw,ImageFont
from common import S,TRAIN,RayScene,strict_pixel,tri_observed
D=Path(__file__).resolve().parent;qa=Path(__import__('os').environ['ANIMAKE_QA']);sys.path.insert(0,str(qa));from posed_glb import PosedGLB;from render_views import Camera,raster,clay
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
SRC=Path(__import__('os').environ['ANIMAKE_AKANE_VRM']);assert sha(SRC)=='68e1b0b1393af9010762dcea2aaa037a92cc4bb6e1c501b8929e45aa99db4409';q=np.load(__import__('os').environ['ANIMAKE_NATIVE_HAIR_NPZ']);source_scout=Path(__import__('os').environ['ANIMAKE_ROOT_SUPPORT_SCOUT']);assert sha(source_scout/'combined-source-scout.sha256')=='b95ae255258279c59b1efa971c7c80f3f2542672ccb9db26e1d6be02db6e61a8'
st=time.monotonic();m=PosedGLB(SRC);parts={p.name:p for p in m.parts()};P=q['P'];F=q['F'];L=q['physical_label'];v,ii,iv=np.unique(q['original_P'],axis=0,return_index=True,return_inverse=True);Q=P[ii]
ff=iv[F[L==1]];E=np.sort(np.stack([ff[:,[0,1]],ff[:,[1,2]],ff[:,[2,0]]],axis=1).reshape(-1,2),axis=1);ed,j,c=np.unique(E,axis=0,return_inverse=True,return_counts=True);own=np.repeat(np.arange(len(ff)),3);i=np.argsort(j,kind='stable');jj=j[i];oo=own[i];pp=np.c_[oo[:-1],oo[1:]][jj[:-1]==jj[1:]];n,lab=connected_components(coo_matrix((np.ones(len(pp)),tuple(pp.T)),shape=(len(ff),len(ff))).tocsr(),directed=False);uv=[np.unique(ff[lab==k])for k in range(n)];cnt=np.zeros(len(v),int)
for u in uv:cnt[u]+=1
common=np.where(cnt==n)[0];assert n==7 and len(common)==1;root=int(common[0]);rootP=Q[root]
for k in range(n):
 f=ff[lab==k];e,c=np.unique(np.sort(np.stack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]],axis=1).reshape(-1,2),axis=1),axis=0,return_counts=True);assert np.all(c==2)and len(np.unique(f))-len(e)+len(f)==2
# Assemble full actual source scene, target face owner labels 1..7 separate from all nonselected.
fo=np.zeros(len(F),int);fo[L==1]=lab+1;cp=[P];cf=[F];fl=[fo];off=len(P)
bodyps=[];bodyfs=[];boff=0;head=next(x['node']for x in m.doc['extensions']['VRM']['humanoid']['humanBones']if x['bone']=='head');hy=m.world()[head][1,3]
for nd,_,name,r in m.surfaces():
 if r['material']==1:continue
 p=parts[name];cp.append(p.points);cf.append(p.triangles+off);off+=len(p.points);fl.append(np.zeros(len(p.triangles),int))
 if r['material']not in [0,2]:continue
 node=m.nodes[nd];sk=m.doc['skins'][node['skin']];ji=np.asarray(sk['joints'])[m.array(r['attributes']['JOINTS_0']).astype(int)];w=m.array(r['attributes']['WEIGHTS_0']);hw=(w*(ji==head)).sum(1);f=p.triangles
 take=(hw[f].min(1)>=.9)&(p.points[f][:,:,1].min(1)>=hy+.06)
 if take.any():
  us,ri=np.unique(f[take],return_inverse=True);bodyps.append(p.points[us]);bodyfs.append(ri.reshape(-1,3)+boff);boff+=len(us)
cp=np.vstack(cp);cf=np.vstack(cf);fl=np.r_[tuple(fl)]
A_P=np.vstack(bodyps);A_F=np.vstack(bodyfs);hair=~np.isin(L,[1,6,7]);f=F[hair];u,ri=np.unique(f,return_inverse=True);H_P=P[u];H_F=ri.reshape(-1,3);H_L=L[hair];assert not np.intersect1d(np.unique(F[L==1]),u).size
support={'scalp_P':A_P,'scalp_F':A_F,'fixed_hair_P':H_P,'fixed_hair_F':H_F,'fixed_hair_owner':H_L}
obs=D/'observed';obs.mkdir(exist_ok=True);truth=D/'evaluator-private';truth.mkdir(exist_ok=True)
np.savez_compressed(obs/'known-support.npz',**support);np.savez_compressed(truth/'native-scene.npz',P=cp,F=cf,face_owner=fl)
center=np.array([rootP[0],rootP[1]-.09,rootP[2]]);span=.31;cams=[Camera(center,span,y,p,size=(S,S))for y,p in TRAIN]
# All actual source native candidate points selected only using source geometry and strict source visibility.
bins=[(5,15),(15,25),(25,35),(35,45)];records=[]
for k in range(n):
 f=ff[lab==k];u=uv[k];g=np.searchsorted(u,f);E=np.unique(np.sort(np.stack([g[:,[0,1]],g[:,[1,2]],g[:,[2,0]]],axis=1).reshape(-1,2),axis=1),axis=0);w=np.linalg.norm(Q[u[E[:,0]]]-Q[u[E[:,1]]],axis=1)*1000;A=coo_matrix((np.r_[w,w],(np.r_[E[:,0],E[:,1]],np.r_[E[:,1],E[:,0]])),shape=(len(u),len(u))).tocsr();dist=dijkstra(A,indices=np.where(u==root)[0][0])
 for lo,hi in bins:
  ids=u[(dist>=lo)&(dist<hi)]
  records.append({'leaf':k+1,'bin_mm':[lo,hi],'candidate_ids':ids.tolist(),'observations':{str(int(i)):{}for i in ids}})
print('source true candidates',sum(len(r['candidate_ids'])for r in records),'nonempty bins',sum(bool(r['candidate_ids']) for r in records),'scalp support triangles',len(A_F),'fixed support hair triangles',len(H_F),flush=True)
data=[]
for j,c in enumerate(cams):
 rays=RayScene(c,cp,cf);h,_,_=raster(c(cp),cf,c.size,False)
 for r in records:
  for x in r['candidate_ids']:
   v=strict_pixel(c,rays,fl,h,Q[x],r['leaf'])
   if v is not None:r['observations'][str(x)][str(j)]=v
 # actual source projection for later source-only visual qualification
 im=clay(cp,cf,h,c);data.append(im)
 print('view',j,c.yaw,c.pitch,'strict visible observations',sum(str(j)in v for r in records for v in r['observations'].values()),flush=True)
packet=[];markers=[];summary=[]
for r in records:
 eligible=[]
 for k,observed in r['observations'].items():
  t=tri_observed(cams,observed)
  if t['qualified']:eligible.append((len(observed),t['max_view_angle_deg'],-int(k),int(k),observed,t))
 row={'leaf':r['leaf'],'bin_mm':r['bin_mm'],'candidate_count':len(r['candidate_ids']),'strict_single_or_multiple_visible_candidates':sum(bool(v)for v in r['observations'].values()),'qualified_candidate_count':len(eligible)}
 if eligible:
  _,_,_,id0,o,t=max(eligible,key=lambda v:v[:3]);mid=f'{r["leaf"]}-{r["bin_mm"][0]}';assert id0!=root
  packet.append({'marker':mid,'leaf':r['leaf'],'root_band_bin_mm':r['bin_mm'],'observed_pixels':o,'primary_camera_index':min(map(int,o)),'tri_observation_qualification':{a:b for a,b in t.items()if a!='position'}})
  markers.append({'marker':mid,'native_point':Q[id0].tolist(),'leaf':r['leaf'],'native_vertex_id':id0});row['selected']=True
 else:row['selected']=False
 summary.append(row)
nM=len(packet);nLeaves=len(set(x['leaf']for x in packet));gates={'strict_multi_view_marker_bins>=10':nM>=10,'actual_leaf_coverage>=4':nLeaves>=4,'known_support_A_B_nonempty_compact':bool(len(A_F)>0 and len(H_F)>0),'target_hair_coordinates_not_in_support_input':True,'native_shared_junction_excluded':True}
qual={'marker_bins_total':len(records),'nonempty_source_bins':sum(bool(r['candidate_count'])for r in summary),'actual_qualified_marker_bins':nM,'source_leaf_count':nLeaves,'strict_actual_visible_marker_observation_count':sum(len(r['observed_pixels'])for r in packet),'source_candidate_visibility_rows':summary,'support_upper_native_head_T':len(A_F),'support_fixed_pure_hair_T':len(H_F),'gates':gates,'passed':all(gates.values())}
a={'source_sha256':sha(SRC),'capture_label_scope':'Strict actual native visible marker pixel designated by source geometry; source target P only private evaluator, shared hidden apex excluded, known support input actual nonselected mesh','camera':[c.describe()for c in cams],'qualified_observations':packet,'support_file_sha256':sha(obs/'known-support.npz')};(obs/'actual-observed-markers.json').write_text(json.dumps(a,indent=2));(truth/'native-markers.json').write_text(json.dumps(markers,indent=2));(D/'qualification.json').write_text(json.dumps({'source_sha256':sha(SRC),'qualification':qual,'actual_capture_wall_seconds':time.monotonic()-st},indent=2))
# Actual source-only visual, exact qualified pixel centers only; no ambiguous near-visible junction.
board=Image.new('RGB',(4*360,3*390+65),(243,240,235));g=ImageDraw.Draw(board);ft=lambda r:ImageFont.load_default(size=r);g.text((9,7),'Actual native root-band strictly visible source landmarks | hidden shared junction omitted',font=ft(25),fill='#243849');g.text((9,39),'Source-assisted designation at actual native vertex, true ray visibility and target-owned pixel; no guessed marker',font=ft(16),fill='#243849')
cols=['#13c7ce','#f2c44e','#e7698e','#80bc69','#f08e49','#9782db','#6c96dc']
for j,im in enumerate(data):
 v=Image.fromarray(im);d=ImageDraw.Draw(v)
 for r in packet:
  p=r['observed_pixels'].get(str(j))
  if p is not None:d.ellipse((p[0]-3,p[1]-3,p[0]+3,p[1]+3),fill=cols[r['leaf']-1],outline='#1a2634',width=1)
 x=(j%4)*360;y=65+(j//4)*390;board.paste(v.resize((360,360)),(x,y+22));g.text((x+6,y+4),f'yaw{cams[j].yaw:g} pitch{cams[j].pitch:g}',font=ft(13),fill='#243849')
board.save(truth/'actual-strict-visible-markers.jpg',quality=90)
print(json.dumps({k:v for k,v in qual.items()if k!='source_candidate_visibility_rows'},indent=2))
