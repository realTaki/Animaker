"""Actual native cuff topology and strict native-visible semantic marker capture."""
from pathlib import Path
import sys,json,time,hashlib
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from PIL import Image,ImageDraw,ImageFont
from common import TRAIN,S,RayScene,strict_pixel,tri
D=Path(__file__).resolve().parent;qa=Path(__import__('os').environ['ANIMAKE_QA']);sys.path.insert(0,str(qa));from posed_glb import PosedGLB;from render_views import Camera,raster,clay
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
SRC=Path(__import__('os').environ['ANIMAKE_AKANE_VRM']);assert sha(SRC)=='68e1b0b1393af9010762dcea2aaa037a92cc4bb6e1c501b8929e45aa99db4409';scout=Path(__import__('os').environ['ANIMAKE_SLEEVE_SCOUT']);assert sha(scout/'source-scout.sha256')=='1fcba170922bce018bf2eabc6efa7fd47618950591d21df4f60c7c2416fb7c13';q=np.load(scout/'private-material3.npz');m=PosedGLB(SRC);parts={p.name:p for p in m.parts()};st=time.monotonic()
P=q['P'];Q=q['Q'];F=q['F'];rf=q['rawF'];L=q['labels'];iv=q['raw_to_physical'];J=q['J'];W=q['W'];srcraw=q['raw_source_index'];f=rf[L==1];g=iv[f]
E=np.sort(np.stack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]],axis=1).reshape(-1,2),axis=1);e,j,c=np.unique(E,axis=0,return_inverse=True,return_counts=True);own=np.repeat(np.arange(len(f)),3);i=np.argsort(j,kind='stable');jj=j[i];oo=own[i];pairs=np.c_[oo[:-1],oo[1:]][jj[:-1]==jj[1:]];n,lab=connected_components(coo_matrix((np.ones(len(pairs)),tuple(pairs.T)),shape=(len(f),len(f))).tocsr(),directed=False);assert n==5 and list(np.bincount(lab))==[256,256,992,160,160]
g0=g[lab==3];uu,rv=np.unique(g0,return_inverse=True);I=rv.reshape(-1,3);V=P[uu];r0=f[lab==3];rawids=np.unique(r0);assert len(rawids)==98
E=np.sort(np.stack([I[:,[0,1]],I[:,[1,2]],I[:,[2,0]]],axis=1).reshape(-1,2),axis=1);ed,ct=np.unique(E,axis=0,return_counts=True);bd=ed[ct==1];bverts=np.unique(bd);nb=np.bincount(bd.ravel(),minlength=len(V));assert len(V)==97 and len(I)==160 and len(V)-len(ed)+len(I)==1 and len(bverts)==32 and np.all(nb[bverts]==2)and np.all(ct<=2)
other=F[np.r_[np.flatnonzero(L!=1),np.flatnonzero(L==1)[lab!=3]]];shared=np.intersect1d(uu,np.unique(other));bc=uu[bverts];collar=np.unique(g[lab==0]);assert np.array_equal(shared,bc)and np.all(np.isin(bc,collar))
# Ordered fixed real boundary loop, positive YZ plane orientation. Topological interior param only.
adj={int(x):[]for x in bverts}
for a,b in bd:adj[int(a)].append(int(b));adj[int(b)].append(int(a))
p0=int(min(adj));border=[p0,int(min(adj[p0]))]
while True:
 a,b=border[-2:];z=next(z for z in adj[b]if z!=a)
 if z==p0:break
 border.append(z)
assert len(border)==32;coords=V[border][:,1:];area=np.sum(coords[:,0]*np.roll(coords[:,1],-1)-coords[:,1]*np.roll(coords[:,0],-1))/2
if area<0:border=[border[0]]+border[1:][::-1]
boundary=np.asarray(border,int);uv=np.zeros((len(V),2));theta=np.arange(len(boundary))*2*np.pi/len(boundary);uv[boundary]=np.c_[np.cos(theta),np.sin(theta)]
# All true chart interior coordinates excluded from this uniform harmonic parameterization.
A=np.zeros((len(V),len(V)));A[ed[:,0],ed[:,1]]=1;A[ed[:,1],ed[:,0]]=1
inner=np.setdiff1d(np.arange(len(V)),boundary);Lap=np.diag(A.sum(1))-A;uv[inner]=np.linalg.solve(Lap[np.ix_(inner,inner)],-Lap[np.ix_(inner,boundary)]@uv[boundary]);X=uv[I];det=(X[:,1,0]-X[:,0,0])*(X[:,2,1]-X[:,0,1])-(X[:,1,1]-X[:,0,1])*(X[:,2,0]-X[:,0,0]);orientation=bool(np.all(det>1e-9)or np.all(det< -1e-9));assert orientation and np.max(np.linalg.norm(uv[inner],axis=1))<1
dist=np.full(len(V),-1,int);dist[boundary]=0;active=set(boundary.tolist())
for k in range(1,4):
 new={z for i in active for z in np.where(A[i]>0)[0]if dist[z]<0};dist[list(new)]=k;active=new
assert np.bincount(dist).tolist()==[32,32,24,9]
# Same physical P/J/W on every target raw seam and original rim shared outside. Native attributes retained.
weights_exact=True;positions_exact=True
for x in uu:
 raw=np.flatnonzero(iv==x);a=raw[0];weights_exact &= np.array_equal(J[raw],np.broadcast_to(J[a],J[raw].shape)) and np.array_equal(W[raw],np.broadcast_to(W[a],W[raw].shape));positions_exact &= np.array_equal(Q[raw],np.broadcast_to(Q[a],Q[raw].shape))
print('native cuff chart fixed source',weights_exact,positions_exact,'orientation',orientation,'layers',np.bincount(dist).tolist(),flush=True)
# Build complete true original source scene using actual full material3 physical vertices plus all other actual source native surfaces.
fo=np.zeros(len(F),int);indexes=np.flatnonzero(L==1);fo[indexes[lab==3]]=1;fo[indexes[lab==0]]=2;fo[indexes[np.isin(lab,[1,2,4])]]=3
cp=[P];cf=[F];fl=[fo];off=len(P);names=[p.get('name','')for p in m.nodes];hand=names.index('Hand_L');desc={hand}
while True:
 ex=set(z for i in desc for z in m.nodes[i].get('children',[]))
 if ex<=desc:break
 desc|=ex
for nd,_,name,r in m.surfaces():
 if r['material']==3:continue
 p=parts[name];owner=np.zeros(len(p.triangles),int)
 if 'skin'in m.nodes[nd]:
  sk=m.doc['skins'][m.nodes[nd]['skin']];ji=np.asarray(sk['joints'])[m.array(r['attributes']['JOINTS_0']).astype(int)];w=m.array(r['attributes']['WEIGHTS_0']);hw=(w*np.isin(ji,list(desc))).sum(1);mask=(hw[p.triangles].mean(1)>=.5)&(p.points[p.triangles][:,:,0].mean(1)<0);owner[mask]=4
 cp.append(p.points);cf.append(p.triangles+off);off+=len(p.points);fl.append(owner)
cp=np.vstack(cp);cf=np.vstack(cf);fl=np.concatenate(fl)
center=V[boundary].mean(0);span=.21;cams=[Camera(center,span,y,p,size=(S,S))for y,p in TRAIN];data=[];observations=[{}for _ in range(len(V))]
# Every actual native chart source landmark visibility; true original target P stays here.
for j,c in enumerate(cams):
 rays=RayScene(c,cp,cf);hit,_,_=raster(c(cp),cf,c.size,False)
 for k,p in enumerate(V):
  elig=[1,2]if dist[k]==0 else[1];o=strict_pixel(c,rays,fl,hit,p,elig)
  if o is not None:observations[k][str(j)]=o
 im=clay(cp,cf,hit,c);data.append(im)
 print('view',j,c.yaw,c.pitch,'strict markers per role',[sum(str(j)in observations[i]for i in np.where(dist==k)[0])for k in range(4)],flush=True)
records=[];selected=[];names=['rim','wall','transition','floor'];roles={}
for k,o in enumerate(observations):
 t=tri(cams,o);sector=int((np.arctan2(uv[k,1],uv[k,0])%(2*np.pi))/(np.pi/2))%4
 records.append({'id':k,'role':names[dist[k]],'qualified':t['qualified'],'sector':sector,'actual_strict_visible_views':len(o),'qualification':t})
 if t['qualified']:selected.append({'id':k,'role':names[dist[k]],'source_observed_pixels':o,'logical_sector':sector})
for name in names:
 q0=[r for r in records if r['role']==name];q1=[r for r in q0 if r['qualified']];roles[name]={'candidate_count':len(q0),'actual_ever_strict_visible':sum(r['actual_strict_visible_views']>0 for r in q0),'qualified_count':len(q1),'qualified_sectors':len(set(r['sector']for r in q1))}
gates={'original_chart_native_topology_and_known_rim':True,'source_raw_twin_position_and_weights_exact':bool(weights_exact and positions_exact),'source_logical_harmonic_chart_valid':bool(orientation),'rim_vis':roles['rim']['qualified_count']>=8 and roles['rim']['qualified_sectors']>=3,'wall_vis':roles['wall']['qualified_count']>=8 and roles['wall']['qualified_sectors']>=3,'transition_vis':roles['transition']['qualified_count']>=4 and roles['transition']['qualified_sectors']>=2,'floor_vis':roles['floor']['qualified_count']>=3}
obs=D/'observed';obs.mkdir(exist_ok=True);priv=D/'evaluator-private';priv.mkdir(exist_ok=True)
# Only known fixed boundary native P and logical topology/observed source pixels; interior true P not in candidate fit packet.
np.savez_compressed(obs/'known-chart-scaffold.npz',logical_UV=uv,original_I=I,boundary=boundary,known_rim_P=V[boundary],source_topological_role=dist)
( obs/'actual-visible-markers.json').write_text(json.dumps({'source_sha256':sha(SRC),'actual_known_camera':[c.describe()for c in cams],'actual_source_qualified_markers':selected,'known_chart_sha256':sha(obs/'known-chart-scaffold.npz')},indent=2))
np.savez_compressed(priv/'native-full-and-chart.npz',full_P=cp,full_F=cf,full_face_owner=fl,source_target_P=V,source_target_I=I,source_target_physical_ids=uu,source_full_material_P=P,source_full_material_F=F,source_full_material_raw_P=Q,source_full_material_raw_F=rf,source_full_material_raw_to_phys=iv,source_raw_source_index=srcraw,source_raw_J=J,source_raw_W=W,target_chart_raw_ids=rawids,target_global_face_ids=indexes[lab==3],fixed_rim=boundary)
( priv/'actual-source-visibility-candidates.json').write_text(json.dumps(records,indent=2))
# Actual original source geometry-only board of strict qualified source pixels, no hidden marker substitute.
b=Image.new('RGB',(3*350,3*380+63),(244,241,235));dr=ImageDraw.Draw(b);ft=lambda z:ImageFont.load_default(size=z);dr.text((9,6),'Actual native cuff | strict visible source chart landmarks',font=ft(24),fill='#243849');dr.text((9,35),'Gold rim, cyan wall, green transition, pink deep floor (only true actual visible marker pixels)',font=ft(15),fill='#243849');colors={'rim':'#f4d759','wall':'#23d8ee','transition':'#8ddf7f','floor':'#ff6eaa'}
for j,im in enumerate(data):
 p=Image.fromarray(im);g=ImageDraw.Draw(p)
 for r in selected:
  o=r['source_observed_pixels'].get(str(j))
  if o is not None:g.ellipse((o[0]-3,o[1]-3,o[0]+3,o[1]+3),fill=colors[r['role']],outline='#243849',width=1)
 x=(j%3)*350;y=63+(j//3)*380;b.paste(p.resize((350,350)),(x,y+22));dr.text((x+6,y+4),f'yaw{cams[j].yaw:g} pitch{cams[j].pitch:g}',font=ft(13),fill='#243849')
b.save(priv/'actual-strict-cavity-markers.jpg',quality=91)
receipt={'source_sha256':sha(SRC),'native_target_chart_T':len(I),'native_target_chart_V':len(V),'native_target_raw_V':len(rawids),'native_fixed_boundary_V':len(boundary),'native_layer_counts':np.bincount(dist).tolist(),'actual_logical_orientation_sign':int(np.sign(det[0])),'actual_roles':roles,'gates':gates,'passed':all(gates.values()),'source_capture_seconds':time.monotonic()-st,'actual_selected_marker_observations':sum(len(r['source_observed_pixels'])for r in selected)}
(D/'qualification.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt,indent=2),flush=True)
