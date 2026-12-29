"""Actual native GLB readback, exact physical seams, selected raster checks."""
from pathlib import Path
import sys,json,hashlib,struct,copy
from collections import Counter
import numpy as np,cv2
from scipy.ndimage import binary_erosion,distance_transform_edt
D=Path(__file__).parent;R=Path(__import__('os').path.expandvars('${ANIMAKE_REPO}'));sys.path.insert(0,str(R))
from base.qa.posed_glb import PosedGLB,join
from base.qa.strict_crossing_gate import exact,cross_exact
from base.qa.render_views import Camera,raster,draw
P=Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_CUFF_WORK}/candidate.glb'));V=D/'candidate.glb'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def decode(p):
 raw=p.read_bytes();jlen=struct.unpack_from('<I',raw,12)[0];j=json.loads(raw[20:20+jlen]);off=20+jlen;bl,kind=struct.unpack_from('<II',raw,off);return j,raw[off+8:off+8+bl]
A=PosedGLB(P);B=PosedGLB(V);A0,ba=decode(P);B0,bb=decode(V);assert bb[:len(ba)]==ba
S={n:(i,k,p)for i,k,n,p in A.surfaces()};T={n:(i,k,p)for i,k,n,p in B.surfaces()}
assert S.keys()==T.keys()
eye_names=['eye.R/0','eye.L/0']; head='head/0'
restore=copy.deepcopy(B0);restore['bufferViews']=restore['bufferViews'][:len(A0['bufferViews'])];restore['accessors']=restore['accessors'][:len(A0['accessors'])];restore['buffers']=A0['buffers']
for n in eye_names:
 i,k,p=T[n];at=restore['meshes'][restore['nodes'][i]['mesh']]['primitives'][k]['attributes'];at['POSITION']=S[n][2]['attributes']['POSITION'];at['NORMAL']=S[n][2]['attributes']['NORMAL']
assert restore==A0
restA={p.name:p for p in A.parts()};restB={p.name:p for p in B.parts()};assert restA.keys()==restB.keys()
part_exact=[]
for n in S:
 a=S[n][2];b=T[n][2];p=restA[n];q=restB[n]
 attrs=[name for name in a['attributes'] if np.array_equal(A.array(a['attributes'][name]),B.array(b['attributes'][name]))]
 fi=np.array_equal(p.triangles,q.triangles);sameP=np.array_equal(p.points,q.points)
 if n not in eye_names:
  assert sameP and fi and set(attrs)==set(a['attributes'])
 else:assert fi and set(attrs)==set(a['attributes'])-{'POSITION','NORMAL'}
 part_exact.append({'part':n,'worldP_exact':bool(sameP),'I_exact':bool(fi),'exact_raw_attributes':attrs})
mp=json.loads((D/'private-native-rings.json').read_text())
def weld(p,f):
 q,inv=np.unique(np.asarray(p,np.float32),axis=0,return_inverse=True);q=q.astype(float);g=inv[f]
 d=np.vstack([g[:,[0,1]],g[:,[1,2]],g[:,[2,0]]]);e,n=np.unique(np.sort(d,axis=1),axis=0,return_counts=True);cnt=Counter(map(tuple,d.tolist()))
 badturn=sum(1 for (u,v),c in zip(e,n) if c==2 and (cnt[u,v]!=1 or cnt[v,u]!=1))
 x=q[g];area=np.linalg.norm(np.cross(x[:,1]-x[:,0],x[:,2]-x[:,0]),axis=1)
 return {'V':len(q),'T':len(g),'E':len(e),'Euler':len(q)-len(e)+len(g),'boundary_edges':int((n==1).sum()),'nonmanifold_edges':int((n>2).sum()),'same_direction_interior_edges':badturn,'degenerate_at1e12':int((area<=1e-12).sum()),
 'strict_pairs':len(exact(q,g,np.ones(len(g),bool)))},q,g
def combined(ps):
 p,f,_=join(ps);return weld(p,f)[0]
def normals(p,F):
 x=np.asarray(p,float)[F];N=np.cross(x[:,1]-x[:,0],x[:,2]-x[:,0]);ar=np.linalg.norm(N,axis=1);return N/np.maximum(ar[:,None],1e-30)
def edge_stats(p,F,rows):
 N=normals(p,F);e=np.sort(np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]),axis=1);faces=np.tile(np.arange(len(F)),3)
 order=np.lexsort((e[:,1],e[:,0]));es=e[order];ff=faces[order];u,idx,n=np.unique(es,axis=0,return_index=True,return_counts=True);g=n==2;P=np.stack([ff[idx[g]],ff[idx[g]+1]],axis=1);a=np.degrees(np.arccos(np.clip(np.sum(N[P[:,0]]*N[P[:,1]],axis=1),-1,1)));edge=u[g]
 strata={'all_internal':np.ones(len(edge),bool),'ring4_shared_inner_transition':np.all(np.isin(edge,rows[4]),axis=1),'ring5_shared_outer_transition':np.all(np.isin(edge,rows[5]),axis=1),'outer_two_band_internal':np.all(np.isin(edge,np.r_[rows[4],rows[5],rows[6]]),axis=1)}
 return {k:{'edge_count':int(mask.sum()),'dihedral_deg_p50_p95_max':np.percentile(a[mask],[50,95,100]).tolist() if mask.any()else None}for k,mask in strata.items()}
def seam_physical_angle(hp,ep,hs,es):
 # Each exact directed seam edge has one adjacent face per surface. Face normals may intentionally differ across eyelid.
 H=np.asarray(hp.points,np.float32);E=np.asarray(ep.points,np.float32)
 def face_map(P,F,ids):
  d={};key={tuple(P[i])for i in ids}
  N=normals(P,F)
  for j,tri in enumerate(F):
   for u,v in zip(tri,np.roll(tri,-1)):
    a,b=tuple(P[u]),tuple(P[v])
    if a in key and b in key and a!=b:
      e=tuple(sorted((a,b)));d.setdefault(e,[]).append((a,b,N[j]))
  return d
 h=face_map(H,hp.triangles,hs);e=face_map(E,ep.triangles,es)
 # old skin loop raw duplicates at UV seam, physical directed rim should exactly one adjacent facet.
 common=set(h)&set(e);valid=[]
 for k in common:
  if len(h[k])==len(e[k])==1:
   a,b,nh=h[k][0];c,d,ne=e[k][0]
   valid.append((a==d and b==c,float(np.degrees(np.arccos(np.clip(np.dot(nh,ne),-1,1))))))
 return {'shared_edges':len(common),'one_face_each_side':len(valid),'opposite_directed':sum(x[0]for x in valid),'physical_cross_seam_angle_deg_p50_p95_max':np.percentile([x[1]for x in valid],[50,95,100]).tolist() if valid else None}
metrics={}
for side in ('R','L'):
 nm=f'eye.{side}/0';r={int(k):np.array(v,int)for k,v in mp[side]['eye_raw_rows'].items()};hs=np.array(mp[side]['skin_raw_ids'],int);last=r[6];inner=np.r_[mp[side]['eye_center_raw_id'],*(r[k]for k in (1,2,3,4))]
 a=S[nm][2]['attributes'];b=T[nm][2]['attributes'];h=T['head/0'][2]['attributes']
 assert np.array_equal(A.array(a['POSITION'])[inner],B.array(b['POSITION'])[inner])
 raw_pair={k:np.array_equal(B.array(b[k])[last],B.array(h[k])[hs])for k in ('POSITION','JOINTS_0','WEIGHTS_0')}
 p=restA[nm];q=restB[nm]
 old_cross=cross_exact(np.asarray(restA['head/0'].points,np.float32).astype(float),restA['head/0'].triangles,np.asarray(p.points,np.float32).astype(float),p.triangles)
 new_cross=cross_exact(np.asarray(restB['head/0'].points,np.float32).astype(float),restB['head/0'].triangles,np.asarray(q.points,np.float32).astype(float),q.triangles)
 raw_dist=np.linalg.norm(q.points[last]-restB['head/0'].points[hs],axis=1)
 NN=normals(q.points,q.triangles);ON=normals(p.points,p.triangles)
 metrics[side]={'inner_world_P_exact':bool(np.array_equal(p.points[inner],q.points[inner])),'inner_raw_P_exact_count':len(inner),'raw_rim_tuple_exact':raw_pair,'world_rim_exact':bool(np.array_equal(q.points[last],restB['head/0'].points[hs])),'world_rim_max_difference_mm':float(raw_dist.max()*1000),
     'single_eye_weld_before':weld(p.points,p.triangles)[0],'single_eye_weld_after':weld(q.points,q.triangles)[0],'head_eye_cross_old':len(old_cross),'head_eye_cross_new':len(new_cross),'actual_old_new_min_facet_dot':float(np.sum(NN*ON,axis=1).min()),'physical_dihedral_old':edge_stats(p.points,p.triangles,r),'physical_dihedral_new':edge_stats(q.points,q.triangles,r),
     'physical_seam':seam_physical_angle(restB['head/0'],q,hs,last)}
sel=['head/0','eye.R/0','eye.L/0','mouth/0']
weld_old=combined([restA[k]for k in sel]);weld_new=combined([restB[k]for k in sel])
# Same skin/mouth/neck/body geometry retained; old head/body 231 prior actual measurements remain exact input.
poses=[]
clip='Look right and return';max_t=B.clip_length(clip)
for t in (0.25,0.5,0.75,1.0):
 assert t<=max_t
 PP={p.name:p for p in B.parts(clip=clip,time=t)};oldPP={p.name:p for p in A.parts(clip=clip,time=t)}
 for side in ('R','L'):
  m=mp[side];rr=m['eye_raw_rows']['6'];ss=m['skin_raw_ids'];N=PP[f'eye.{side}/0'].points[rr];H=PP['head/0'].points[ss]
  poses.append({'clip':clip,'t':t,'side':side,'exact_shared_world':bool(np.array_equal(N,H)),'max_gap_mm':float(np.linalg.norm(N-H,axis=1).max()*1000),'head_motion_mm':float(np.linalg.norm(PP['head/0'].points-restB['head/0'].points,axis=1).max()*1000),'nonoptic_pose_P_I_exact':all(np.array_equal(PP[n].points,oldPP[n].points)and np.array_equal(PP[n].triangles,oldPP[n].triangles)for n in PP if n not in eye_names)})
# actual source gauge same prior historical views
acq=np.load(__import__('os').path.expandvars('${ANIMAKE_MANJU_MARKER_WORK}/acquisition.npz'));pre=json.load(open(__import__('os').path.expandvars('${ANIMAKE_MANJU_MARKER_WORK}/preflight.json')))
axis=pre['global_alignment']['axis']+pre['global_alignment']['rigid_x_offset_px'];top=pre['crown_common_raw_crop_y'];W,H=320,380;target=[0,1.45,0];span=.38;mag=H/span/(520/.273);M=np.array([[mag,0,W/2-axis*mag],[0,mag,H/2-(1.61064-target[1])*H/span-top*mag]])
chin=int(round(H/2-(1.61064-.273-target[1])*H/span));fs=[0,45,70,90,138]
def actual_render(k,m,parts,C):
 pp=[p for p in parts.values()if not p.name.startswith('hair.')];P,F,o=join(pp);off=np.r_[0,np.cumsum([len(p.triangles)for p in pp])];lookup={p.name:i for i,p in enumerate(pp)};xyz=C(P);hit,bar,near=raster(xyz,F,C.size,np.array([not p.two_sided for p in pp])[o]);out={};visible=(hit>=0)
 for side in ('R','L'):
  nm=f'eye.{side}/0';j=lookup[nm];p=pp[j];start,end=off[j:j+2];owner=(hit>=start)&(hit<end);idx=np.zeros(len(p.points),int)
  for r,ids in mp[side]['eye_raw_rows'].items():idx[ids]=int(r)
  face_outer=idx[p.triangles].max(1)
  band=np.full(hit.shape,-1,int);band[owner]=face_outer[hit[owner]-start]
  out[side]={'owner':owner,'protected':owner&(band<=3)}
 return visible,out
image_arrays={};raster_rows=[]
for f in fs:
 i=int(np.flatnonzero(acq['frames']==f)[0]);yaw=float(acq['yaw'][f]);C=Camera(target,span,yaw,0,(H,W))
 a,oa=actual_render('old',A,restA,C);b,ob=actual_render('new',B,restB,C)
 source=cv2.warpAffine(acq['mask'][i].astype('uint8'),M,(W,H),flags=cv2.INTER_NEAREST).astype(bool)
 row={'frame':f,'yaw':yaw,'old_new_head_mask_exact':bool(np.array_equal(a[:chin],b[:chin])),'old_head_roi_source_iou':float((a[:chin]&source[:chin]).sum()/(a[:chin]|source[:chin]).sum()),'new_head_roi_source_iou':float((b[:chin]&source[:chin]).sum()/(b[:chin]|source[:chin]).sum()),'old_new_full_mask_iou':float((a&b).sum()/(a|b).sum()),'eyes':{}}
 for s in ('R','L'):
  old=oa[s]['owner'];new=ob[s]['owner'];n=int(old.sum());m=int(new.sum());den=(old|new).sum()
  protected=oa[s]['protected']&ob[s]['protected'];protected=binary_erosion(protected,iterations=2)
  image_arrays[f'{f}_{s}_old']=old;image_arrays[f'{f}_{s}_new']=new;image_arrays[f'{f}_{s}_protected']=protected
  row['eyes'][s]={'old_visible_px':n,'new_visible_px':m,'owner_iou':float((old&new).sum()/den)if den else None,'area_ratio':m/n if n else None,'interior_common_eroded_px':int(protected.sum()),'gate_applicable':n>=20,'mask_gate_pass':None if n<20 else ((old&new).sum()/den>=.9 and .9<=m/n<=1.1)}
 raster_rows.append(row)
np.savez_compressed(D/'native-visible-masks.npz',**image_arrays)
res={'source_sha256':sha(P),'candidate_sha256':sha(V),'actual_glb_JSON_except_new_optic_accessors_exact':True,'original_BIN_prefix_exact':True,'actual_nonoptic_parts_exact':sum(x['worldP_exact']for x in part_exact),'all_old_render_parts':len(part_exact),'parts':part_exact,'eyes':metrics,'selected_head_shell_physical_old':weld_old,'selected_head_shell_physical_new':weld_new,'native_poses':poses,'old_neck_head_body_prior231_strict_unchanged_geometry':bool(np.array_equal(restA['head/0'].points,restB['head/0'].points)and np.array_equal(restA['skin.shared-body-field/0'].points,restB['skin.shared-body-field/0'].points)),'actual_source_raster':raster_rows,'native_visible_mask_sha256':sha(D/'native-visible-masks.npz'),'scope':'Actual old and candidate native body, head/optic P/I/UV/J/W and exact selected facial-shell topology. Existing old neck/body overlap remains identical, no whole role contact/face expression claim. Native eye-owner raster is measured comparative visibility, not source truth.'}
(D/'geometry-receipt.json').write_text(json.dumps(res,indent=2)+'\n')
print(json.dumps({k:v for k,v in res.items()if k not in ('parts',)},indent=2))
