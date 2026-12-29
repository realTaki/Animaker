"""Actual native GLB readback, no model fitting. All original and interpolated partial-blink gates."""
import json,sys,copy,struct,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
D=Path(__file__).parent;sys.path.insert(0,__import__('os').path.expandvars('${ANIMAKE_REPO}'))
from base.qa.posed_glb import PosedGLB,join
from base.qa.strict_crossing_gate import exact,cross_exact
from base.qa.render_views import Camera,raster
P=Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_OPTICAL_TANGENT_WORK}/candidate.glb'));Q=D/'candidate.glb';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def decode(p):
 raw=p.read_bytes();n=struct.unpack_from('<I',raw,12)[0];j=json.loads(raw[20:20+n]);o=20+n;s=struct.unpack_from('<I',raw,o)[0];return j,raw[o+8:o+8+s]
a,b=decode(P);c,d=decode(Q);assert d[:len(b)]==b
old=PosedGLB(P);new=PosedGLB(Q);S={n:(i,k,p)for i,k,n,p in old.surfaces()};T={n:(i,k,p)for i,k,n,p in new.surfaces()};assert S.keys()==T.keys()
sel=['head/0','eye.R/0','eye.L/0','mouth/0']; changed=sel[:3]
restore=copy.deepcopy(c);restore['bufferViews']=restore['bufferViews'][:len(a['bufferViews'])];restore['accessors']=restore['accessors'][:len(a['accessors'])];restore['buffers']=a['buffers'];restore['animations']=restore['animations'][:len(a['animations'])]
for name in changed:
 n,k,p=T[name];mi=c['nodes'][n]['mesh'];m=restore['meshes'][mi]
 m['primitives'][k].pop('targets');m.pop('weights')
 if 'extras'in a['meshes'][mi]:m['extras']=a['meshes'][mi]['extras']
 else:m.pop('extras')
assert restore==a
P0={p.name:p for p in old.parts()};N0={p.name:p for p in new.parts()};assert all(np.array_equal(x.points,N0[n].points)and np.array_equal(x.triangles,N0[n].triangles)for n,x in P0.items())
mp=json.loads((D/'private-native-rings.json').read_text());cp=json.loads((D/'private-chart.json').read_text());br=json.loads((D/'build-receipt.json').read_text())
delta={n:new.array(T[n][2]['targets'][0]['POSITION'])for n in changed};dn={n:new.array(T[n][2]['targets'][0]['NORMAL'])for n in changed}
head=T['head/0'][2]['attributes'];h=new.array(head['POSITION']);p0=new.array(head['POSITION']);rawd={}
for s in ('R','L'):
 n=f'eye.{s}/0';at=T[n][2]['attributes'];eye=new.array(at['POSITION']);m=mp[s];rr=np.array(m['eye_raw_rows']['6']);hs=np.array(m['skin_raw_ids']);dups=[]
 for i,jj in zip(rr,hs):
  ids=np.flatnonzero(np.all(h==h[jj],axis=1));dups.extend(ids.tolist());assert np.all(delta['head/0'][ids]==delta[n][i])
 axes=np.asarray(cp[s]['axes']);C=np.asarray(cp[s]['center']);X=(eye-C)@axes.T*1000;rim=X[rr];l,r=cp[s]['canthi_ring_indices'];chord=np.interp(X[:,0],rim[[l,r],0],rim[[l,r],1]);lower=X[:,1]-chord<=1e-9
 rawd[s]={'P_J_W_exact':all(np.array_equal(new.array(at[k])[rr],new.array(head[k])[hs])for k in ('POSITION','JOINTS_0','WEIGHTS_0')),'rim_delta_exact':bool(np.array_equal(delta[n][rr],delta['head/0'][hs])),'duplicate_skin_rim_rows_equal':len(set(dups)),'protected_optic_lower_rows':int(lower.sum()),'protected_lower_delta0':bool(np.all(delta[n][lower]==0)),'center_delta0':bool(np.all(delta[n][m['eye_center_raw_id']]==0)),'lower_arc_delta0':bool(np.all(delta[n][rr[cp[s]['lower_ring_indices']]]==0))}
# Independent exact physical graph support from actual native head geometry/rim
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
hF=N0['head/0'].triangles;hq,hi=np.unique(h,axis=0,return_inverse=True);gf=hi[hF];E=np.unique(np.sort(np.vstack((gf[:,[0,1]],gf[:,[1,2]],gf[:,[2,0]])),axis=1),axis=0);L=np.linalg.norm(hq[E[:,1]]-hq[E[:,0]],axis=1)
G=coo_matrix((np.r_[L,L],(np.r_[E[:,0],E[:,1]],np.r_[E[:,1],E[:,0]])),shape=(len(hq),len(hq))).tocsr();support=np.zeros(len(hq),bool)
for s in ('R','L'):support|=dijkstra(G,directed=False,indices=hi[mp[s]['skin_raw_ids']],min_only=True)*1000<18.
outside_head_delta0=bool(np.all(delta['head/0'][~support[hi]]==0))
def weld(p,f):
 q,inv=np.unique(np.asarray(p,np.float32),axis=0,return_inverse=True);q=q.astype(float);g=inv[f];d=np.vstack([g[:,[0,1]],g[:,[1,2]],g[:,[2,0]]]);e,n=np.unique(np.sort(d,axis=1),axis=0,return_counts=True);cnt=Counter(map(tuple,d.tolist()));bad=sum(1 for (u,v),c in zip(e,n) if c==2 and(cnt[u,v]!=1 or cnt[v,u]!=1));tri=q[g];area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1);cross=exact(q,g,np.ones(len(g),bool))
 return {'V':len(q),'T':len(g),'Euler':len(q)-len(e)+len(g),'boundary':int((n==1).sum()),'nonmanifold':int((n>2).sum()),'misdirected':bad,'degenerate_1e12':int((area<=1e-12).sum()),'strict_pairs':len(cross),'strict_face_pairs_first20':cross[:20].tolist(),'min_area2_m2':float(area.min())}
def norms(p,F):
 tri=np.asarray(p,float)[F];n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);return n/np.maximum(np.linalg.norm(n,axis=1)[:,None],1e-30)
def seam(ps):
 rows={}
 for s in ('R','L'):
  q=ps[f'eye.{s}/0'];h=ps['head/0'];rr=mp[s]['eye_raw_rows']['6'];hs=mp[s]['skin_raw_ids'];x=q.points[rr];y=h.points[hs]
  rows[s]={'exact':bool(np.array_equal(x,y)),'gap_mm':float(np.linalg.norm(x-y,axis=1).max()*1000)}
 return rows
old_poses=[]
for x in old.doc['animations']:
 clip=x['name'];time=old.clip_length(clip)*.5
 p={z.name:z for z in old.parts(clip=clip,time=time)};q={z.name:z for z in new.parts(clip=clip,time=time)}
 old_poses.append({'clip':clip,'time':time,'all_P_I_exact':all(np.array_equal(p[n].points,q[n].points)and np.array_equal(p[n].triangles,q[n].triangles)for n in p)})
base_ps=[N0[n]for n in sel];basep,basef,_=join(base_ps)
changed_f=np.concatenate([np.any(np.any(delta[n]!=0,axis=1)[N0[n].triangles],axis=1)if n in delta else np.zeros(len(N0[n].triangles),bool)for n in sel])
context=[N0[n]for n in N0 if n not in sel];ctxp,ctxf,_=join(context)
cross=lambda pp,ff:set(map(tuple,cross_exact(np.asarray(pp,np.float32).astype(float),ff,np.asarray(ctxp,np.float32).astype(float),ctxf,selected_a=changed_f)))
ctx0=cross(basep,basef);baseN=norms(basep,basef)
acq=np.load(__import__('os').path.expandvars('${ANIMAKE_MANJU_MARKER_WORK}/acquisition.npz'));fs=[0,45,70,90]
def visibility(ps):
 pp=[p for p in ps.values() if not p.name.startswith('hair.')];p,f,o=join(pp);off=np.r_[0,np.cumsum([len(x.triangles)for x in pp])];di={x.name:i for i,x in enumerate(pp)};res=[]
 for k in fs:
  C=Camera([0,1.45,0],.38,float(acq['yaw'][k]),0,(380,320));hit,_,_=raster(C(p),f,C.size,np.array([not x.two_sided for x in pp])[o]);r={}
  for s in ('R','L'):
   ix=di[f'eye.{s}/0'];mask=(hit>=off[ix])&(hit<off[ix+1]);r[s]=int(mask.sum())
  res.append({'frame':k,'eye_owner_pixels':r})
 return res
samples={};rows=[]
for w in (0.,.25,.5,.75,1.):
 p={q.name:q for q in new.parts(morphs={'Blink':w})};samples[w]=p
 pp,ff,_=join([p[n]for n in sel]);assert np.array_equal(ff,basef)
 weldr=weld(pp,ff);newctx=cross(pp,ff);dot=np.sum(baseN*norms(pp,ff),axis=1)
 row={'weight':w,'weld':weldr,'seam':seam(p),'min_facet_dot':float(dot.min()),'nonpositive_facet_dot_count':int((dot<=0).sum()),'unaffected_context_P_I_exact':all(np.array_equal(p[n].points,N0[n].points)and np.array_equal(p[n].triangles,N0[n].triangles)for n in p if n not in changed),'local_context_strict_pairs':len(newctx),'new_context_pairs':len(newctx-ctx0),'new_context_pairs_first20':sorted(newctx-ctx0)[:20],'visible':visibility(p)}
 rows.append(row);print('weight',w,'strict',weldr['strict_pairs'],'ctx new',row['new_context_pairs'],'dot',row['min_facet_dot'],'front',row['visible'][0],flush=True)
keys=new.clip_keys('Blink and return');times=np.sort(np.r_[keys,(keys[1:]+keys[:-1])/2]);expected=[0,.25,.5,.75,1,.75,.5,.25,0]
cliprows=[]
for time,exp in zip(times,expected):
 mus=new._at_time('Blink and return',float(time));vals=np.array([mus[(T[n][0],'weights')][0]for n in changed]);assert np.all(vals==vals[0]);w=float(vals[0]);p={q.name:q for q in new.parts(clip='Blink and return',time=float(time))};d1={q.name:q for q in new.parts(morphs={'Blink':w})}
 exactm=all(np.array_equal(p[n].points,d1[n].points)and np.array_equal(p[n].triangles,d1[n].triangles)for n in p)
 # Key interpolation matches previously sampled physical weight states within native FP tolerance.
 cliprows.append({'time':float(time),'expected_weight':exp,'actual_weight':w,'direct_all_P_I_exact':exactm,'actual_neutral_P_I_exact':bool(all(np.array_equal(p[n].points,N0[n].points)and np.array_equal(p[n].triangles,N0[n].triangles)for n in p))if exp==0 else None,'seam':seam(p)})
look=[]
for w in (.5,1.):
 p={q.name:q for q in new.parts(morphs={'Blink':w},clip='Look right and return',time=.5)}
 pp,ff,_=join([p[n]for n in sel]);look.append({'weight':w,'Look_time':.5,'seam':seam(p),'weld':weld(pp,ff)})
gates={
 'original_exact_default_and_4_prior_native_clip_states':all(x['all_P_I_exact']for x in old_poses),
 'raw_shared_and_preserved_lower_center_local_support':all(all(x[k]for k in ('P_J_W_exact','rim_delta_exact','protected_lower_delta0','center_delta0','lower_arc_delta0')) for x in rawd.values()) and outside_head_delta0 and rawd['R']['protected_optic_lower_rows']==144 and rawd['L']['protected_optic_lower_rows']==138,
 'all5_morph_geometry':all(x['weld']['Euler']==2 and not any(x['weld'][k]for k in ('boundary','nonmanifold','misdirected','degenerate_1e12','strict_pairs')) and x['min_facet_dot']>0 and all(z['exact']for z in x['seam'].values()) and x['unaffected_context_P_I_exact']for x in rows),
 'no_new_changed_context_strict':all(x['new_context_pairs']==0 for x in rows),
 'all9_clip_direct_equivalent_and_return':all(x['direct_all_P_I_exact']and abs(x['actual_weight']-x['expected_weight'])<1e-7 and all(z['exact']for z in x['seam'].values())for x in cliprows)and cliprows[0]['actual_neutral_P_I_exact'] and cliprows[-1]['actual_neutral_P_I_exact'],
 'both_native_Look_morph_seam_and_physical':all(all(z['exact']for z in x['seam'].values()) and x['weld']['Euler']==2 and not any(x['weld'][k]for k in ('boundary','nonmanifold','misdirected','degenerate_1e12','strict_pairs'))for x in look),
 'front_visible_partial_aperture_each':all(.55<=rows[-1]['visible'][0]['eye_owner_pixels'][s]/rows[0]['visible'][0]['eye_owner_pixels'][s]<=.90 and rows[-1]['visible'][0]['eye_owner_pixels'][s] < rows[2]['visible'][0]['eye_owner_pixels'][s] < rows[0]['visible'][0]['eye_owner_pixels'][s] for s in ('R','L'))
}
out={'source_sha256':sha(P),'candidate_sha256':sha(Q),'orig_BIN_prefix_exact':True,'orig_JSON_restore_exact':True,'original_all_native_neutral_P_I_exact':True,'actual_whole_T':sum(len(p.triangles)for p in N0.values()),'actual_original_meshes':len(N0),'native_raw':rawd,'head_local_support_raw_rows':int(support[hi].sum()),'outside_support_head_P_delta0':outside_head_delta0,'native_old_clip_checks':old_poses,'native_morphs':rows,'old_local_context_strict_pair_count':len(ctx0),'native_clip_interpolation':cliprows,'native_Look_plus_Blink':look,'numeric_gates':gates,'passes':sum(gates.values()),'gate_count':len(gates),'scope':'Strict intersections exclude coplanar/tangencies and are sampled (not swept); original unrelated contacts retained. Source neutral approximate only; actual partial optical disc warp, no independent iris-cover claim.'}
(D/'geometry-receipt.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(gates,indent=2))
