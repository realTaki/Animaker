from pathlib import Path
import json,hashlib,struct,copy,sys,collections,time
import numpy as np
from scipy.ndimage import binary_erosion,binary_fill_holes,distance_transform_edt
from scipy.interpolate import BSpline
from PIL import Image
S=Path('/workspace/animake-manju-marker-head62'); N=Path('/workspace/animake-manju-neck-continuity62'); F=Path('/workspace/animake-manju-face-fair62')
R=Path('/home/ubuntu/animaker-migration62/consolidated-role-worktree')
sha=lambda x:hashlib.sha256(Path(x).read_bytes()).hexdigest()
hasharr=lambda x:hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
load=lambda p:json.loads(Path(p).read_text())
def almost(x,y,at=1e-9):assert np.allclose(x,y,atol=at,rtol=0),(x,y)
def lock(d,f):
 rec={}
 for row in (d/f).read_text().splitlines():
  digest,path=row.split(maxsplit=1);path=path.lstrip('*');assert sha(d/path)==digest,(d,path);rec[path]=digest
 return rec
nlock=lock(N,'handoff.sha256');flock=lock(F,'source-manifest.sha256')
for f in ['prereg-source.sha256','evaluation-source.sha256','external-eval-source.sha256']:lock(N,f)
nfreeze=load(N/'candidate-freeze.json');ffreeze=load(F/'candidate-freeze.json');fl=load(F/'fit-lock.json')
for k,h in ffreeze['files'].items():assert sha(F/k)==h
for k,h in fl['sourceHashes'].items():assert sha(F/k)==h
pre=load(S/'preflight.json');old=load(S/'actual-evaluation.json');ncfg=load(N/'config.json');fprot=load(F/'protocol.json')
assert sha(S/'acquisition.npz')==ncfg['acquisition_sha256']==fprot['input']['acquisitionEvaluationOnly']
assert sha(S/'preflight.json')==ncfg['source_preflight_sha256']==fprot['input']['preflight']
assert sha(S/'actual-evaluation.json')==ncfg['prior_receipt_sha256']==fprot['input']['baselineEvaluation']
assert sha(S/'independent-qa.json')==ncfg['prior_independent_qa_sha256']
assert sha(S/'editable-controls.npz')==ncfg['source_ctrl_sha256']
assert sha(R/'tasks/manju/inputs/turntables/gemini-bald-bust.mp4')==ncfg['source_video_sha256']
assert sha(R/'researches/Q2/e17/notes/Manju.json')==fprot['input']['e17Notes']
assert sha(N/'pinned-fit/head_neck.py')==ncfg['e17_head_neck_sha256']==sha(R/'base/fit/head_neck.py')
assert sha(N/'pinned-fit/outline_surface.py')==ncfg['e17_outline_surface_sha256']==sha(R/'base/fit/outline_surface.py')
assert ncfg['fixed_cameras']==pre['global_alignment']; assert ncfg['neck_limits']==pre['neck_limits_head_relative']
a=np.load(S/'acquisition.npz',allow_pickle=False);tr=np.load(N/'train-only.npz',allow_pickle=False);trr=load(N/'train-receipt.json')
assert sha(N/'train-only.npz')==trr['train_only_sha256']; assert sha(N/'train-receipt.json')==nfreeze['train_receipt_sha256']
ids={int(x):i for i,x in enumerate(a['frames'])}
assert list(tr['frame'])==ncfg['train']==pre['frame_split']['train']==nfreeze['fit_train'];assert ncfg['held']==pre['frame_split']['shape_only_held']==nfreeze['protected_held_not_read'];assert not set(tr['frame'])&set(ncfg['held'])
assert np.array_equal(tr['masks'],np.stack([a['mask'][ids[i],ncfg['top']:]for i in tr['frame']]))
assert np.array_equal(tr['yaws'],a['yaw'][tr['frame']]); assert a['trust'][tr['frame']].all()
g=pre['global_alignment'];H=pre['height_px'];top=pre['crown_common_raw_crop_y']
assert np.array_equal(tr['slides'],-(g['axis']+g['rigid_x_offset_px']*np.cos(np.radians(tr['yaws']))))
for k,name in [('masks','mask_array_sha256'),('yaws','yaws_sha256'),('slides','slides_sha256')]:assert hasharr(tr[k])==trr[name]
print('exact locks, source and train only verified',len(nlock),len(flock),flush=True)
def decode(path):
 r=Path(path).read_bytes();assert struct.unpack_from('<4sII',r)==(b'glTF',2,len(r))
 n,k=struct.unpack_from('<I4s',r,12);assert k==b'JSON';j=json.loads(r[20:20+n]);size,k=struct.unpack_from('<I4s',r,20+n);assert k==b'BIN\0' and size==len(r)-28-n
 b=r[n+28:];pr,=j['meshes'][0]['primitives']; assert len(j['nodes'])==len(j['meshes'])==1 and pr.get('mode',4)==4
 def acc(i):
  x=j['accessors'][i];v=j['bufferViews'][x['bufferView']];off=v.get('byteOffset',0)+x.get('byteOffset',0);dtype=np.dtype({5126:'<f4',5123:'<u2',5125:'<u4'}[x['componentType']]);c={'SCALAR':1,'VEC2':2,'VEC3':3}[x['type']]
  out=np.ndarray((x['count'],c),dtype,buffer=b,offset=off,strides=(v.get('byteStride',c*dtype.itemsize),dtype.itemsize)).copy();return out,off
 P,po=acc(pr['attributes']['POSITION']); normals,no=acc(pr['attributes']['NORMAL']); uv,_=acc(pr['attributes']['TEXCOORD_0']); f,_=acc(pr['indices'])
 return dict(P=P,N=normals,UV=uv,F=f.reshape(-1,3),po=po,no=no,doc=j,bin=b,prefix=r[:n+28])
paths={'A':S/'marker-head-joined.glb','neck':N/'candidate.glb','face':F/'candidate-fair.glb'}
raw={k:decode(p)for k,p in paths.items()}
assert sha(paths['A'])==nfreeze['source_sha256']==fprot['input']['glb'];assert sha(paths['neck'])==nfreeze['candidate_sha256'];assert sha(paths['face'])==ffreeze['files']['candidate-fair.glb']
b=raw['A'];P=b['P'];I=b['F'].astype(int);N0=b['N'];w,rep,index=np.unique(P,axis=0,return_index=True,return_inverse=True);idx=index.reshape(-1);w=w.astype(float);f=idx[I];E=collections.defaultdict(list)
for i,t in enumerate(f):
 for x,y in zip(t,np.roll(t,-1)):E[tuple(sorted((int(x),int(y))))].append((i,int(x),int(y)))
assert all(len(v)==2 and v[0][1:]==v[1][1:][::-1] for v in E.values());edge=np.array(list(E));adj=np.array([[u[0][0],u[1][0]]for u in E.values()])
def geometry(v):
 tri=v[f];cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);area=np.linalg.norm(cross,axis=1);normal=cross/area[:,None]
 turn=np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i',normal[adj[:,0]],normal[adj[:,1]]),-1,1)))
 return tri,cross,area,normal,turn
sys.path.insert(0,str(S/'pinned/base/qa'));from strict_crossing_gate import exact
geo={};phys={}
for k,r in raw.items():
 Q=r['P']; O=r['N']; assert np.array_equal(r['F'],b['F']) and np.array_equal(r['UV'],b['UV'])
 j0,j1=copy.deepcopy(b['doc']),copy.deepcopy(r['doc'])
 for j in (j0,j1):
  for key in ('min','max'):j['accessors'][0].pop(key,None)
 assert j0==j1
 binary=bytearray(r['bin']);binary[r['po']:r['po']+P.nbytes]=P.tobytes();binary[r['no']:r['no']+N0.nbytes]=N0.tobytes();assert bytes(binary)==b['bin']
 v=Q[rep].astype(float);assert np.array_equal(v[idx],Q) and len(np.unique(Q,axis=0))==len(w)
 t,c,A,no,turn=geometry(v);assert A.min()>0
 crosses=exact(v,f,np.ones(len(f),bool));assert not len(crosses)
 V=float(np.einsum('ij,ij->i',t[:,0],np.cross(t[:,1],t[:,2])).sum()/6)
 actualmin,actualmax=Q.min(0),Q.max(0); meta=r['doc']['accessors'][0];bounds=np.array_equal(np.array(meta['min'],np.float32),actualmin) and np.array_equal(np.array(meta['max'],np.float32),actualmax)
 cap= (rep[f]//73).max(1)==72
 cap_bad=int((np.einsum('ij,ij->i',O[I].mean(1),no)[cap]<0).sum())
 phys[k]={'rawVertices':len(Q),'weldedVertices':len(v),'triangles':len(f),'edges':len(edge),'Euler':len(v)-len(edge)+len(f),'volume':V,'strictPairs':len(crosses),'degenerate':int((A==0).sum()),'wrongWinding':0,'badEdges':0,'maxPosDisplacementH':float(np.linalg.norm(Q.astype(float)-P,axis=1).max()),'changedRawP':int((Q!=P).any(1).sum()),'changedRawN':int((O!=N0).any(1).sum()),'P_accessor_bounds_exact':bool(bounds),'unitNormalMinMax':np.linalg.norm(O.astype(float),axis=1)[[np.argmin(np.linalg.norm(O.astype(float),axis=1)),np.argmax(np.linalg.norm(O.astype(float),axis=1))]].tolist(),'globalTurnsAbove40':int((turn>40).sum()),'capNegativeMeanNormal':cap_bad}
 geo[k]=(v,t,c,A,no,turn);print(k,phys[k],flush=True)
# Neck exact protected geometry, same binary prefix, exact neck local physical angles.
nr=load(N/'result.json');fr=load(F/'result.json')
neck=raw['neck'];face=raw['face']
assert b['prefix']==neck['prefix']
assert np.array_equal(P.reshape(73,73,3)[:61],neck['P'].reshape(73,73,3)[:61]);assert np.array_equal(P[:,1],neck['P'][:,1])
assert np.array_equal(N0.reshape(73,73,3)[:60],neck['N'].reshape(73,73,3)[:60]);assert np.array_equal(N0.reshape(73,73,3)[72],neck['N'].reshape(73,73,3)[72])
rows=rep[f]//73;local=(rows[adj].max((1,2))>=59)&(rows[adj].max((1,2))<72)
neckt={}
for l,k in [('A','A'),('B','neck')]:
 t=geo[k][-1][local];neckt[l]={'count':len(t),'p95':float(np.percentile(t,95)),'max':float(t.max()),'above40':int((t>40).sum())}
 for key,x in [('neck_p95_deg',np.percentile(t,95)),('neck_max_deg',t.max()),('neck_fixed_edges',len(t)),('neck_above40',(t>40).sum())]:almost(x,nr['physical'][l][key])
assert int(((geo['A'][-1][local]<=40)&(geo['neck'][-1][local]>40)).sum())==nr['physical']['new_neck_gt40_edge_count']==0
# Independent actual direct section through all triangle edges (duplicate witnesses harmless).
l,r=np.vstack([I[:,[j,(j+1)%3]] for j in range(3)]).T
def section(k,y,yaw=None):
 V=raw[k]['P'].astype(float)*H;d=-V[:,1];ok=(np.minimum(d[l],d[r])<=y)&(np.maximum(d[l],d[r])>y);L,Rr=l[ok],r[ok];assert len(L)
 t=(y-d[L])/(d[Rr]-d[L]);x=V[L]+(V[Rr]-V[L])*t[:,None]
 if yaw is None:return np.ptp(x[:,[0,2]],axis=0)
 co,si=np.cos(np.radians(yaw)),np.sin(np.radians(yaw));q=g['axis']+g['rigid_x_offset_px']*co-g['surface_center_z_px']*si+x[:,0]*co-x[:,2]*si
 return [float(q.min()),float(q.max())]
neck_width={}
for lab,k in [('A','A'),('B','neck')]:
 o=nr['mechanical_width_sections'][lab];arr=[]
 for rr in o:
  vals=section(k,H*rr['yH']);almost(vals,[rr['x_width_px'],rr['z_depth_px']]);arr.append(vals.tolist())
 neck_width[lab]=arr
ratio={k:v[-1][0]/v[0][0] for k,v in neck_width.items()}
for k,v in ratio.items():almost(v,nr['mechanical_flare_ratio_A_B'][k])
almost(neck_width['B'][-1][0]/neck_width['A'][-1][0],nr['lower_width_ratio_B_over_A'])
assert ratio['B']<=1.15 and (ratio['A']-ratio['B'])/(ratio['A']-1)>=.4
# Direct source neck qualification independent implementation, every reported row both arms.
limits=ncfg['neck_limits'];first=int(min(limits['front'],limits['back'])-.2*H);stop=int(max(limits['front'],limits['back']));y=np.arange(first,stop)+.5
oldrows={x['frame']:x for x in old['marker_rows']}; neckrows={x['frame']:x for x in nr['rows']}; facerows={x['frame']:x for x in fr['rows']}
allobservations=0;neckheld=[]
for fo,q in neckrows.items():
 o=oldrows[fo];assert q['yaw']==o['yaw'] and q['cameraQualified']==o['cameraQualified']
 assert hasharr(a['mask'][ids[fo]])==q['source_mask_sha256']==o['raw_source_mask_sha256']
 assert q['whole']['A']==o['arms']['marker-new']
 co,si=np.cos(np.radians(q['yaw'])),np.sin(np.radians(q['yaw']));ox=g['axis']+g['rigid_x_offset_px']*co
 almost(q['camera']['centerX'],(ox-g['surface_center_z_px']*si)/2);almost(q['camera']['centerY'],(top/2-180)/264)
 if not q['cameraQualified']:assert not q['neck_observed'];continue
 source=a['mask'][ids[fo],top+first:top+stop]
 ee=np.vstack([np.where(source.any(1),source.argmax(1),np.nan),np.where(source.any(1),source.shape[1]-source[:,::-1].argmax(1),np.nan)])
 e=ee-ox;out=np.vstack([-e[0],e[1]])-.35*y;finite=np.isfinite(out);run=np.minimum.accumulate(np.where(finite,out,np.inf),axis=1)
 prefix=finite&~np.maximum.accumulate(finite&(out>=run+.008*H),axis=1)
 fac=(si>.25,si<-.25);usable=np.array([(y>limits['chin'])&(y<(limits['front']if qf else limits['back']))for qf in fac]) &prefix & np.isfinite(e)&(np.abs(np.gradient(np.nan_to_num(e),axis=1))<.6)
 rows=list(zip(*np.nonzero(usable)));assert len(rows)==len(q['neck_observed'])
 for (side,j),reported in zip(rows,q['neck_observed']):
  assert reported['side']==('left'if side==0 else'right') and reported['row_down_px']==y[j] and reported['source_px']==ee[side,j]
  val=[section(k,y[j],q['yaw'])[side] for k in ('A','neck')]
  almost(val,[reported['A'],reported['B']])
  almost(np.abs(np.array(val)-ee[side,j]),[reported['A_abs_error'],reported['B_abs_error']])
  allobservations+=1
  if q['split']=='held':neckheld.append(np.abs(np.array(val)-ee[side,j]))
assert len(neckheld)==219
ma=np.mean(neckheld,axis=0);almost(ma,[nr['metrics']['held']['neck_mae_px'][k]for k in 'AB'])
print('neck qualified source observations',allobservations,'held',len(neckheld),'MAE',ma,'turn',neckt,'flare ratios',ratio,flush=True)
# Actual facial geometry envelope independent polynomial implementation.
def env(v):
 x=np.abs(v[:,0]);y=-v[:,1];z=v[:,2]
 t=np.clip(np.stack([(x-.015)/.06,(.35-x)/.08,(y-.48)/.08,(.94-y)/.06,(z-.12)/.10],axis=1),0,1)
 return np.prod(t**3*(10-15*t+6*t*t),axis=1)
v=geo['face'][0];base=geo['A'];new=geo['face'];en=env(w)>0;move=(v!=w).any(1);assert np.array_equal(face['P'][:,:2],P[:,:2]);assert np.array_equal(v[~en],w[~en])
touch=move[f].any(1);fan=np.zeros(len(w),bool);fan[np.unique(f[touch])]=True;assert np.array_equal(face['N'][~fan[idx]],N0[~fan[idx]])
assert phys['face']['changedRawP']==406 and phys['face']['changedRawN']==548
almost((base[4]*new[4]).sum(1).min(),fr['physical']['minFacetDot']);almost((new[3]/base[3]).min(),fr['physical']['minAreaRatio'])
mid=w[edge].mean(1);x=np.abs(mid[:,0]);hh=-mid[:,1];front=(base[4][adj,2].min(1)>.25)&(mid[:,2]>.05)
rg={'medial':front&(x>=.04)&(x<.12)&(hh>=.61)&(hh<.85),'browMedial':front&(x>=.04)&(x<.12)&(hh>=.61)&(hh<.69),'muzzleMedial':front&(x>=.04)&(x<.12)&(hh>=.77)&(hh<.85),'broad':front&(x>=.04)&(x<.33)&(hh>=.53)&(hh<.93),'supportBoundary':(en[edge].sum(1)==1)|((env(mid)==0)&touch[adj].any(1))}
turns={}
for k,mask in rg.items():
 t0,t1=base[-1][mask],new[-1][mask];r=fr['edgeAngles'][k];turns[k]=[len(t0),float(np.percentile(t0,95)),float(np.percentile(t1,95)),float((t1-t0).max())]
 for a0,rr in [(t0,r['old']),(t1,r['new'])]:
  assert len(a0)==rr['count'];almost(np.percentile(a0,95),rr['p95Degrees']);almost(a0.max(),rr['maxDegrees']);almost(np.median(a0),rr['p50Degrees'])
 almost((t1-t0).max(),r['maxIncreaseDeg'])
ii=np.flatnonzero(rg['supportBoundary']);j=ii[np.argmax((new[-1]-base[-1])[ii])];assert edge[j].tolist()==[2524,2525]
delta=v-w;third=[next(z for z in f[t]if z not in edge[j])for t in adj[j]]
print('face boundary witness',edge[j],adj[j],base[-1][j],new[-1][j],delta[third,2],flush=True)
# Actual source annotation points from original e17 notes: independent triangle-plane solve.
notes=load(R/'researches/Q2/e17/notes/Manju.json')['front'];anchors=load(F/'anchor-map-private.json');assert notes['frame']==0
items=[]
for k in ('eye.R','eye.L'):
 p=np.asarray(notes[k]);ext=[np.argmin(p[:,0]),np.argmax(p[:,0]),np.argmin(p[:,1]),np.argmax(p[:,1])]
 for tag,i in zip(('leftmost','rightmost','uppermost','lowermost'),ext):items.append((k+'.'+tag,p[i]))
for i,p in enumerate(notes['mouth']):items.append((f'mouth.{i}',np.asarray(p)))
y0=a['yaw'][0];co,si=np.cos(np.radians(y0)),np.sin(np.radians(y0));origin=g['axis']+g['rigid_x_offset_px']*co-g['surface_center_z_px']*si
xy=np.c_[origin+H*(w[:,0]*co-w[:,2]*si),top-H*w[:,1]];depth=w@np.array([si,0,co]);txy=xy[f]
AA=np.stack([txy[:,:,0],txy[:,:,1],np.ones((len(f),3))],1);det=np.linalg.det(AA);good=(abs(det)>1e-10)&(base[4]@np.array([si,0,co])>0)
drifts=[];Bm=[]
def design(v0):
 u=np.clip((np.abs(v0[:,0])-.015)/.335,0,1);hh=np.clip((-v0[:,1]-.48)/.46,0,1)
 knot=lambda n:np.r_[np.zeros(4),np.linspace(0,1,n-2)[1:-1],np.ones(4)]
 xx=BSpline.design_matrix(u,knot(5),3).toarray();yy=BSpline.design_matrix(hh,knot(6),3).toarray()
 return (xx[:,:,None]*yy[:,None,:]).reshape(len(v0),30)*env(v0)[:,None]
B=design(w)
for (name,point),r0 in zip(items,anchors):
 assert name==r0['name'];almost(point,r0['sourceFullFilmXY'])
 xy0=point-np.array(pre['raw_crop_xyxy'][:2]);ids0=np.flatnonzero(good);ww=np.linalg.solve(AA[good],np.broadcast_to(np.r_[xy0,1.],(len(ids0),3))[...,None])[...,0]
 hits=ww.min(1)>=-1e-8;ids0,ww=ids0[hits],ww[hits];score=np.einsum('ij,ij->i',ww,depth[f[ids0]]);picked=int(np.argmax(score));ii=ids0[picked];bary=ww[picked]
 assert int(ii)==r0['actualTriangle'];assert f[ii].tolist()==r0['actualWeldedIndices'];almost(bary,r0['barycentric'])
 drifts.append(float(np.linalg.norm(bary@delta[f[ii]])));Bm.append(bary@B[f[ii]])
almost(drifts,fr['physical']['actualAnchorDriftH']);assert np.linalg.matrix_rank(Bm,tol=1e-9)==11
print('face turns and 11 actual source proxy anchors',turns,'max drift',max(drifts),flush=True)
# Actual baseline per-frame & arithmetic plus independent full held masks (no color/depth render).
for k,r0 in facerows.items():
 o=oldrows[k];assert r0['baseline']==o['arms']['marker-new'] and r0['yaw']==o['yaw'] and r0['cameraQualified']==o['cameraQualified'] and r0['split']==o['split']
 assert hasharr(a['mask'][ids[k]])==o['raw_source_mask_sha256']
def masks(k,yaw):
 q=raw[k]['P'].astype(float)*(260/264);rad=np.radians(yaw);co,si=np.cos(rad),np.sin(rad)
 center=(g['axis']+g['rigid_x_offset_px']*co-g['surface_center_z_px']*si)/2;cy=(top/2-180)/264
 t=np.c_[center+264*(q[:,0]*co-q[:,2]*si),180+264*(cy-q[:,1])][I]
 v=q[I];norm=np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]);valid=norm@np.array([si,0,co])>0
 m=np.zeros((400,310),bool)
 for a0,b0,c0 in t[valid]:
  # Independent determinant of oriented triangle edges at pixel centers.
  xlo,ylo=np.maximum(np.floor(np.min([a0,b0,c0],axis=0)).astype(int),0);xhi,yhi=np.minimum(np.ceil(np.max([a0,b0,c0],axis=0)).astype(int),[309,399])
  if xlo>xhi or ylo>yhi:continue
  x=np.arange(xlo,xhi+1)[None,:]+.5;y=np.arange(ylo,yhi+1)[:,None]+.5
  ab=b0-a0;bc=c0-b0;ca=a0-c0
  den=ab[0]*(c0-a0)[1]-ab[1]*(c0-a0)[0]
  if abs(den)<1e-12:continue
  h1=(ab[0]*(y-a0[1])-ab[1]*(x-a0[0]))/den
  h2=(bc[0]*(y-b0[1])-bc[1]*(x-b0[0]))/den
  h3=(ca[0]*(y-c0[1])-ca[1]*(x-c0[0]))/den
  m[ylo:yhi+1,xlo:xhi+1]|=(h1>=-1e-8)&(h2>=-1e-8)&(h3>=-1e-8)
 return binary_fill_holes(m),center
def metric(src,obj,roi):
 a0=(src&~binary_erosion(src))&roi;b0=(obj&~binary_erosion(obj))&roi
 u=distance_transform_edt(~b0)[a0];v=distance_transform_edt(~a0)[b0]
 return dict(iouObservedROI=float((src&obj&roi).sum()/((src|obj)&roi).sum()),symmetricContourPx=float((u.mean()+v.mean())/2),p95SourceToActualPx=float(np.percentile(u,95)),sourceAndActualEdgePx=[int(a0.sum()),int(b0.sum())])
checks=0
for frame in ncfg['held']:
 yaw=oldrows[frame]['yaw'];src=np.asarray(Image.fromarray(a['mask'][ids[frame]]).resize((310,400),Image.Resampling.NEAREST))>0
 y,x=np.mgrid[:400,:310];h=(y-top/2)/260;common=(h>=3/520)&(h<(520-2)/520)
 for k in raw:
  obj,cx=masks(k,yaw);v=common.copy();ear=(h>=.55)&(h<=.84);ang=abs((yaw+180)%360-180)
  if ang<28 or ang>152:v&=~ear
  elif ang<66 or ang>120:v&=~(ear&((x>cx) if yaw%360<180 else(x<cx)))
  actual={'ear_omitted':metric(src,obj,v),'all_observable_down_to_chin':metric(src,obj,common)}
  ref=oldrows[frame]['arms']['marker-new']if k=='A' else neckrows[frame]['whole']['B']if k=='neck' else facerows[frame]['candidate']
  for domain in actual:
   for name,value in actual[domain].items():almost(value,ref[domain][name],1e-10)
  if k=='A':assert neckrows[frame]['whole']['A']==facerows[frame]['baseline']==ref
  checks+=1
 print('held exact',frame,'3 arms',flush=True)
# recompute aggregate from all archived rows; gates explicitly.
summaries={}
for k,rows,ar in [('neck',neckrows,('A','B')),('face',facerows,('baseline','candidate'))]:
 ss={}
 for split in ('train','held'if k=='neck'else'shape-only-held'):
  selected=[r for r in rows.values() if r['cameraQualified']and r['split']==split]
  ss[split]={}
  for arm in ar:
   ss[split][arm]={}
   for dm in ('ear_omitted','all_observable_down_to_chin'):
    met={}
    for field in ('symmetricContourPx','iouObservedROI'):
     val=float(np.mean([(r['whole'][arm]if k=='neck'else r[arm])[dm][field] for r in selected]))
     ref=(nr['metrics'][split]['whole'][arm] if k=='neck'else fr['means'][split][arm])[dm][field]
     almost(val,ref);met[field]=val
    ss[split][arm][dm]=met
 summaries[k]=ss
assert checks==39
assert nr['gates']['held_neck_error']==False and nr['gates']['physical_neck_curvature']==False and sum(nr['gates'].values())==5
assert fr['gate']['medialFairing']==False and fr['gate']['boundaryNoNewCliff']==False and sum(fr['gate'].values())==3
receipt={'scope':'Independent actual read-only source, raw GLB, exact physical static triangle checks and selected observation metrics of two sealed separate rejected role-local variants; no fit, color render, new candidate, production or source adjustments. Same known source/camera, shape-only historical held, no true 3D/camera truth.',
 'neckManifestSHA256':sha(N/'handoff.sha256'),'faceManifestSHA256':sha(F/'source-manifest.sha256'),'allManifestEntriesVerified':{'neck':len(nlock),'face':len(flock)},'actualGLBSHA256':{k:sha(p)for k,p in paths.items()},'bothCandidateNonPositionNormalBufferBytesExact':True,'sameRawIndicesUVAndMetadata':True,'sameWeldEquivalenceAndOrientation':True,'allOriginalTrainOnlyMaskYawSlideArraysExact':True,'actualPhysical':phys,'neck':{'protectedRowsExact':True,'qualifiedSourceRowsRecomputed':allobservations,'heldQualifiedRows':len(neckheld),'heldMAE':ma.tolist(),'widthSections':{'A':neck_width['A'],'B':neck_width['B']},'flareRatio':ratio,'truePhysicalLocalAngles':neckt,'gates':nr['gates']},'face':{'allX_YExact':True,'nonSupportPAndOutsideNormalFanExact':True,'realSourceProxyAnchorCount':len(anchors),'anchorMaxDriftH':max(drifts),'anchorRank':11,'regionEdgeStats':turns,'worstBoundaryWeldedEdge':edge[j].tolist(),'worstBoundaryFaces':adj[j].tolist(),'gates':fr['gate']},'independentFullHeldArmMaskCount':checks,'all39BaselineSourceMasksAndRecordedBaselineMetricsExact':True,'allMeanContourAndIoURecalculated':summaries,
 'visual':{'neck':'Removed lower flare but visible fixed upper pinching and hard new horizontal neck ridge (especially f86); source has smooth oblique jaw/throat/nape. Face/head unchanged. Art reject.','face':'Small local medial shading/relief change but same embossed blank orbital/muzzle shelf and squared jaw. No credible art progression; centerline transverse tangent regresses. Original neck remains flared. Art reject.','disposition':'Both separate studies are valid negative results. Retain original marker-head checkpoint and both scoped evidence, neither new candidate nor composition accepted.'}}
Pout=Path('/tmp/animake-manju-dual-independent-qa62.json');Pout.write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
print('QA complete',sha(Pout),flush=True)
