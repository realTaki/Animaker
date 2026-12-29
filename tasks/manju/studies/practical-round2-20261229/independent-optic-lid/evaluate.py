"""Actual standard GLB readback: independent static closed optics, true sliding skin."""
import json,hashlib,sys,struct,copy,time
from pathlib import Path
from collections import Counter
import numpy as np
from geom import bary,intersect
D=Path(__file__).parent;sys.path.insert(0,__import__('os').path.expandvars('${ANIMAKE_REPO}'))
from base.qa.posed_glb import PosedGLB,join
from base.qa.strict_crossing_gate import exact,cross_exact
from base.qa.render_views import Camera,raster
P=Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_OPTICAL_TANGENT_WORK}/candidate.glb'));Q=D/'candidate.glb';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def decode(p):
 raw=p.read_bytes();n=struct.unpack_from('<I',raw,12)[0];j=json.loads(raw[20:20+n]);o=20+n;s=struct.unpack_from('<I',raw,o)[0];return j,raw[o+8:o+8+s]
a,b=decode(P);c,d=decode(Q);assert d[:len(b)]==b
old=PosedGLB(P);new=PosedGLB(Q);S={n:(i,k,p)for i,k,n,p in old.surfaces()};T={n:(i,k,p)for i,k,n,p in new.surfaces()};assert S.keys()==T.keys()
eyenames=['eye.R/0','eye.L/0'];modify=['head/0',*eyenames];skin=['head/0','mouth/0'];sel=[*skin,*eyenames]
restore=copy.deepcopy(c);restore['bufferViews']=restore['bufferViews'][:len(a['bufferViews'])];restore['accessors']=restore['accessors'][:len(a['accessors'])];restore['buffers']=a['buffers'];restore['animations']=restore['animations'][:len(a['animations'])]
for n in eyenames:
 i,k,p=T[n];mi=c['nodes'][i]['mesh'];pr=restore['meshes'][mi]['primitives'][k];pr['attributes']=S[n][2]['attributes'];pr['indices']=S[n][2]['indices']
i,k,p=T['head/0'];mi=c['nodes'][i]['mesh'];m=restore['meshes'][mi];m['primitives'][k].pop('targets');m.pop('weights')
if 'extras'in a['meshes'][mi]:m['extras']=a['meshes'][mi]['extras']
else:m.pop('extras')
assert restore==a
A0={p.name:p for p in old.parts()};B0={p.name:p for p in new.parts()}
def same_original(x,y):
 return all(np.array_equal(x[n].points,y[n].points[:len(x[n].points)]) and np.array_equal(x[n].triangles,y[n].triangles[:len(x[n].triangles)])for n in x)
assert same_original(A0,B0)
mp=json.loads((D/'private-native-rings.json').read_text());cp=json.loads((D/'private-chart.json').read_text());br=json.loads((D/'build-receipt.json').read_text())
def phys(p):return np.asarray(p,np.float32).astype(float)
def weld(p,f):
 q,inv=np.unique(phys(p),axis=0,return_inverse=True);g=inv[f];edges=np.vstack([g[:,[0,1]],g[:,[1,2]],g[:,[2,0]]]);e,num=np.unique(np.sort(edges,axis=1),axis=0,return_counts=True);cnt=Counter(map(tuple,edges.tolist()));bad=sum(1 for (u,v),c in zip(e,num)if c==2 and(cnt[u,v]!=1 or cnt[v,u]!=1));tri=q[g];area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1);cross=exact(q,g,np.ones(len(g),bool))
 # physical boundary loop sizes
 border=e[num==1];adj={}
 for u,v in border:
  adj.setdefault(int(u),set()).add(int(v));adj.setdefault(int(v),set()).add(int(u))
 remaining=set(adj);loops=[]
 while remaining:
  pend=[remaining.pop()];count=0
  while pend:
   u=pend.pop();count+=1
   for v in adj[u]:
    if v in remaining:remaining.remove(v);pend.append(v)
  loops.append(count)
 return {'V':len(q),'T':len(g),'Euler':len(q)-len(e)+len(g),'boundary':len(border),'boundary_components':sorted(loops),'nonmanifold':int((num>2).sum()),'misdirected':bad,'degenerate_1e12':int((area<=1e-12).sum()),'strict_pairs':len(cross),'strict_face_pairs_first20':cross[:20].tolist(),'min_area2_m2':float(area.min())}
def crossparts(a,b):
 return cross_exact(phys(a.points),a.triangles,phys(b.points),b.triangles)
def normal(p,f):
 t=p[f];n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);return n/np.maximum(np.linalg.norm(n,axis=1)[:,None],1e-30)
def part_weld(ps,ns):
 p,f,_=join([ps[n]for n in ns]);return weld(p,f)
readback={}
for side,name in zip(('R','L'),eyenames):
 p=S[name][2];q=T[name][2];attrs={k:bool(np.array_equal(old.array(v),new.array(q['attributes'][k])[:len(old.array(v))]))for k,v in p['attributes'].items()};assert all(attrs.values())
 f=A0[name].triangles;g=B0[name].triangles;assert np.array_equal(f,g[:len(f)])
 rr=mp[side]['eye_raw_rows']['6'];hh=mp[side]['skin_raw_ids'];head=T['head/0'][2]['attributes'];at=q['attributes']
 rawsame=all(np.array_equal(new.array(at[k])[rr],new.array(head[k])[hh])for k in ('POSITION','JOINTS_0','WEIGHTS_0'))
 shell=weld(B0[name].points,g);readback[side]={'old_all_original_front_attributes_exact':attrs,'old_front_I_prefix_exact':True,'native_eye_no_morph_target':not bool(q.get('targets')),'actual_new_V':len(B0[name].points),'actual_new_T':len(g),'native_neutral_intended_attachment_raw_P_J_W_exact':rawsame,'native_neutral_attachment_world_exact':bool(np.array_equal(B0[name].points[rr],B0['head/0'].points[hh])),'actual_independent_closed_optical_shell':shell}
 # Cap contacts independent of head are checked separately below.
oldposes=[]
for av in old.doc['animations']:
 name=av['name'];t=old.clip_length(name)*.5;p={x.name:x for x in old.parts(clip=name,time=t)};q={x.name:x for x in new.parts(clip=name,time=t)};oldposes.append({'clip':name,'t':t,'all_original_P_I_exact':same_original(p,q)})
Dhead=new.array(T['head/0'][2]['targets'][0]['POSITION']);head=B0['head/0'];H=old.array(S['head/0'][2]['attributes']['POSITION']);HF=head.triangles;h0normal=normal(head.points,HF);changed_face=np.any(np.any(Dhead!=0,axis=1)[HF],axis=1)
# Actual graph support independent.
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
Hq,hiv=np.unique(H,axis=0,return_inverse=True);Hg=hiv[HF];E=np.unique(np.sort(np.vstack((Hg[:,[0,1]],Hg[:,[1,2]],Hg[:,[2,0]])),axis=1),axis=0);dd=np.linalg.norm(Hq[E[:,0]]-Hq[E[:,1]],axis=1)*1000
graph=coo_matrix((np.r_[dd,dd],(np.r_[E[:,0],E[:,1]],np.r_[E[:,1],E[:,0]])),shape=(len(Hq),len(Hq))).tocsr();support=np.zeros(len(Hq),bool);regs={}
for s in ('R','L'):reg=dijkstra(graph,directed=False,indices=hiv[mp[s]['skin_raw_ids']],min_only=True)<28.;support|=reg;regs[s]=reg[hiv]
assert np.all(Dhead[~support[hiv]]==0)
context=[B0[n]for n in B0 if n not in sel];ctxP,ctxF,_=join(context)
def headctx(ps):
 p=ps['head/0'];return set(map(tuple,cross_exact(phys(p.points),p.triangles,phys(ctxP),ctxF,selected_a=changed_face)))
ctx0=headctx(B0);capctx={}
for name in eyenames:
 e=B0[name];mask=np.arange(len(e.triangles))>=len(A0[name].triangles)
 capctx[name]=len(cross_exact(phys(e.points),e.triangles,phys(ctxP),ctxF,selected_a=mask))
capmouth={}
for name in eyenames:
 e=B0[name];mouth=B0['mouth/0'];capmouth[name]=len(crossparts(e,mouth))
eyeeye=len(crossparts(B0['eye.R/0'],B0['eye.L/0']))
acq=np.load(__import__('os').path.expandvars('${ANIMAKE_MANJU_MARKER_WORK}/acquisition.npz'));fs=[0,45,70,90,138]
def visibility(ps):
 pp=[p for p in ps.values()if not p.name.startswith('hair.')];p,f,o=join(pp);off=np.r_[0,np.cumsum([len(x.triangles)for x in pp])];di={x.name:i for i,x in enumerate(pp)};res=[];masks={}
 for frame in fs:
  C=Camera([0,1.45,0],.38,float(acq['yaw'][frame]),0,(380,320));hit,_,_=raster(C(p),f,C.size,np.array([not x.two_sided for x in pp])[o]);row={'frame':frame,'eyes':{}}
  for s in ('R','L'):
   n=f'eye.{s}/0';ix=di[n];m=(hit>=off[ix])&(hit<off[ix+1]);front=m&(hit<off[ix]+len(A0[n].triangles));back=m&~front
   row['eyes'][s]={'owner':int(m.sum()),'original_front':int(front.sum()),'new_posterior':int(back.sum())};masks[(frame,s)]=m
  res.append(row)
 return res,masks
vold,mold=visibility(A0);rows=[];masks={}
for w in (0.,.25,.5,.75,1.):
 ps={p.name:p for p in new.parts(morphs={'Blink':w})};h=ps['head/0'];dot=np.sum(h0normal*normal(h.points,HF),axis=1)
 zw=part_weld(ps,skin);ctx=headctx(ps);xc={n:crossparts(ps[n],h)for n in eyenames};v,m=visibility(ps);masks[w]=m
 row={'weight':w,'head_mouth_shell':zw,'head_skin_min_relative_facet_dot':float(dot.min()),'head_skin_nonpositive_facet_count':int((dot<=0).sum()),'head_skin_changed_face_relative_angle_p95_deg':float(np.percentile(np.degrees(np.arccos(np.clip(dot[changed_face],-1,1))),95)),'head_eye_strict_pairs':{n:len(x)for n,x in xc.items()},'head_eye_first20':{n:x[:20].tolist()for n,x in xc.items()},'both_closed_optics_all_world_P_I_exact':all(np.array_equal(ps[n].points,B0[n].points)and np.array_equal(ps[n].triangles,B0[n].triangles)for n in eyenames),'all_unrelated_P_I_exact':all(np.array_equal(ps[n].points,B0[n].points)and np.array_equal(ps[n].triangles,B0[n].triangles)for n in ps if n!='head/0'),'old_head_local_ctx_count':len(ctx0),'local_ctx_count':len(ctx),'new_ctx_pairs':len(ctx-ctx0),'new_ctx_first20':sorted(ctx-ctx0)[:20],'visibility':v}
 rows.append(row);print('w',w,'head shell strict',zw['strict_pairs'],'eye cross',row['head_eye_strict_pairs'],'ctx new',row['new_ctx_pairs'],'dot',row['head_skin_min_relative_facet_dot'],'front',v[0],flush=True)
# Actual serialized native chart triangle overlap depths for eight weights. No merely vertex clearance.
clearance=[]
for w in (.125,.25,.375,.5,.625,.75,.875,1.):
 ps={p.name:p for p in new.parts(morphs={'Blink':w})};row={'weight':w,'eyes':{}}
 for s in ('R','L'):
  h=ps['head/0'];x=ps[f'eye.{s}/0'];cc=cp[s];axes=np.array(cc['axes']);C=np.array(cc['center']);chart=(h.points-C)@axes.T*1000;oc=(x.points-C)@axes.T*1000;F=x.triangles[:396];front=oc[F];R=oc[mp[s]['eye_raw_rows']['6']];lr=cc['canthi_ring_indices'];fids=np.flatnonzero(np.any(regs[s][h.triangles],axis=1));lo=front[:,:,:2].min(1);hi=front[:,:,:2].max(1);mins=1e9;minmargin=1e9;samples=0;neg=0
  for f in h.triangles[fids]:
   a=chart[f];ab=a[:,:2];matches=np.flatnonzero(((hi>=ab.min(0)-1e-8)&(lo<=ab.max(0)+1e-8)).all(1))
   for k in matches:
    poly=intersect(ab,front[k,:,:2])
    if not len(poly):continue
    for xy in poly:
     b=bary(xy,ab);c=bary(xy,front[k,:,:2])
     if b is None or c is None:continue
     dist=float(b@a[:,2]-c@front[k,:,2]);margin=.15*w*min(1.,max(0.,min(xy[0]-R[lr[0],0],R[lr[1],0]-xy[0]))/3.)
     mins=min(mins,dist);minmargin=min(minmargin,dist-margin);samples+=1;neg+=int(dist<-.002)
  row['eyes'][s]={'actual_overlap_polygon_vertex_count':samples,'minimum_depth_clearance_mm':mins,'minimum_margin_residual_mm':minmargin,'below_minus_.002mm_count':neg}
 clearance.append(row);print('clearance',w,row['eyes'],flush=True)
keys=new.clip_keys('Blink and return');times=np.sort(np.r_[keys,(keys[1:]+keys[:-1])/2]);expected=[0,.25,.5,.75,1,.75,.5,.25,0];cliprows=[]
for t,ex in zip(times,expected):
 v=float(new._at_time('Blink and return',float(t))[(T['head/0'][0],'weights')][0]);p={x.name:x for x in new.parts(clip='Blink and return',time=float(t))};q={x.name:x for x in new.parts(morphs={'Blink':v})};e=all(np.array_equal(p[n].points,q[n].points)and np.array_equal(p[n].triangles,q[n].triangles)for n in p)
 cliprows.append({'t':float(t),'actual_weight':v,'expected_weight':ex,'direct_all_P_I_exact':e,'full_neutral_P_I_exact':all(np.array_equal(p[n].points,B0[n].points)and np.array_equal(p[n].triangles,B0[n].triangles)for n in p)if ex==0 else None})
look=[]
for w in (.5,1.):
 p={x.name:x for x in new.parts(clip='Look right and return',time=.5,morphs={'Blink':w})};q={x.name:x for x in new.parts(clip='Look right and return',time=.5)}
 look.append({'weight':w,'look_time':.5,'same_static_eye_P_I_as_look_alone':all(np.array_equal(p[n].points,q[n].points)and np.array_equal(p[n].triangles,q[n].triangles)for n in eyenames),'actual_head_eye_strict_pairs':{n:len(crossparts(p[n],p['head/0']))for n in eyenames},'head_mouth_shell':part_weld(p,skin)})
neutral=[]
for f in fs:
 for s in ('R','L'):
  u=mold[(f,s)];v=masks[0.][(f,s)];den=(u|v).sum();neutral.append({'frame':f,'side':s,'old_new_visible_mask_iou':float((u&v).sum()/den)if den else None,'old_pixels':int(u.sum()),'new_pixels':int(v.sum())})
badkeys=('nonmanifold','misdirected','degenerate_1e12','strict_pairs')
gates={
 'exact_old_neutral_attrs_and_native_4_clip_states_and_closed_optics':all(x['all_original_P_I_exact']for x in oldposes)and all(z['native_eye_no_morph_target']and z['native_neutral_attachment_world_exact'] and z['actual_independent_closed_optical_shell']['Euler']==2 and z['actual_independent_closed_optical_shell']['boundary']==0 and not any(z['actual_independent_closed_optical_shell'][k]for k in badkeys)for z in readback.values())and not any(capctx.values())and not any(capmouth.values())and not eyeeye,
 'native_neutral_new_posterior_invisible_and_original_owner_iou':all(x['old_new_visible_mask_iou']is None or x['old_new_visible_mask_iou']>=.99 for x in neutral)and not any(v['new_posterior']for z in rows[0]['visibility']for v in z['eyes'].values()),
 'actual_exported_triangle_clearance_at_8_weights':all(v['minimum_margin_residual_mm']>=-.002 for x in clearance for v in x['eyes'].values()),
 'all5_head_open_topology_positive_no_self_or_eye_cross':all(x['head_mouth_shell']['boundary_components']==[36,36]and not any(x['head_mouth_shell'][k]for k in badkeys)and x['head_skin_min_relative_facet_dot']>0 and not any(x['head_eye_strict_pairs'].values())and x['all_unrelated_P_I_exact']for x in rows),
 'no_new_changed_head_context_strict_pairs':all(x['new_ctx_pairs']==0 for x in rows),
 'native_clip9_direct_and_return_and_concurrent_Look':all(x['direct_all_P_I_exact']and abs(x['actual_weight']-x['expected_weight'])<1e-7 for x in cliprows)and cliprows[0]['full_neutral_P_I_exact']and cliprows[-1]['full_neutral_P_I_exact'] and all(x['same_static_eye_P_I_as_look_alone'] and not any(x['actual_head_eye_strict_pairs'].values()) and not any(x['head_mouth_shell'][k]for k in badkeys)for x in look),
 'actual_native_visible_occlusion_each':all(rows[-1]['visibility'][0]['eyes'][s]['owner']<=.15*rows[0]['visibility'][0]['eyes'][s]['owner']and rows[-1]['visibility'][0]['eyes'][s]['owner']<rows[2]['visibility'][0]['eyes'][s]['owner']<rows[0]['visibility'][0]['eyes'][s]['owner']for s in ('R','L'))
}
out={'source_sha256':sha(P),'candidate_sha256':sha(Q),'original_BIN_prefix_exact':True,'original_JSON_restored_exact':True,'old_default_original_P_I_exact':True,'whole_T_old':sum(len(x.triangles)for x in A0.values()),'whole_T_new':sum(len(x.triangles)for x in B0.values()),'actual_eyes':readback,'actual_context_cap_cross':capctx,'actual_eye_mouth_cross':capmouth,'actual_eye_eye_cross':eyeeye,'local_old_ctx_pairs':len(ctx0),'actual_head_morph_local_raw_rows':int(np.any(Dhead!=0,axis=1).sum()),'actual_outside_support_delta0':True,'old_native_4_pose_checks':oldposes,'actual_native_neutral_visibility':neutral,'actual_native_morph_rows':rows,'triangle_clearance_actual_native':clearance,'actual_clip_rows':cliprows,'actual_native_concurrent_look':look,'gates':gates,'passes':sum(gates.values()),'gate_count':len(gates),'scope':'Independent closed optical shells, head aperture remains deliberately separate. True strict contact excludes coplanar/tangency and sampled not swept. Native old context unchanged or actual new pairs shown. Source neutral only.'}
(D/'geometry-receipt.json').write_text(json.dumps(out,indent=2,default=lambda x:x.item())+'\n');print(json.dumps(gates,indent=2))
