import hashlib,sys,json
from pathlib import Path
from collections import Counter
import numpy as np
D=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(D/'frozen-kit/base/qa'));from posed_glb import PosedGLB
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
old=PosedGLB(D/'run/willow-r2-v5b.glb');new=PosedGLB(D/'sleeve/willow-v6b.glb')
sel={f'{q} {s}/0'for q in ['coat sleeve','turned sleeve cuff']for s in ['R','L']}
A={n:(ni,k,p)for ni,k,n,p in old.surfaces()};B={n:(ni,k,p)for ni,k,n,p in new.surfaces()}
assert A.keys()==B.keys()
assert old.nodes==new.nodes and old.doc['skins']==new.doc['skins'] and old.doc['animations']==new.doc['animations'] and old.doc['materials']==new.doc['materials'] and old.doc['scenes']==new.doc['scenes']
assert bytes(new.file.bin).startswith(bytes(old.file.bin))
def array(m,n,k):return m.array((A if m is old else B)[n][2]['attributes'][k])
def pose(m,clip,t):return {v.name:v for v in m.parts(clip=clip,time=t)}
def topology(P,F):
 E=Counter(tuple(sorted([int(a),int(b)]))for f in F for a,b in zip(f,np.roll(f,-1)))
 edge=Counter(E.values());deg=(np.linalg.norm(np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]),axis=1)<1e-12).sum()
 return dict(count=int(len(F)),vertices=int(len(P)),edges=dict(edge),degenerate=int(deg))
proof={};total0=total=0
for n,(_a,_k,p0) in A.items():
 p1=B[n][2]
 for k in p0['attributes']:
  if n in sel and k in ('POSITION','NORMAL'):continue
  assert np.array_equal(old.array(p0['attributes'][k]),new.array(p1['attributes'][k])),(n,k)
 assert p0.get('material')==p1.get('material')
 assert np.array_equal(old.triangles(n,p0),new.triangles(n,p1))
 T0=old.triangles(n,p0);T=new.triangles(n,p1);total0+=len(T0);total+=len(T)
 if n in sel:
  oldP,newP=array(old,n,'POSITION'),array(new,n,'POSITION')
  t0,t1=topology(oldP,T0),topology(newP,T)
  assert t0==t1 and t1['degenerate']==0
  fixed=np.r_[np.arange(18),np.arange(144,178),np.arange(304,320)]if n.startswith('coat sleeve') else np.r_[np.arange(16),np.arange(112,144),np.arange(240,256)]
  assert np.array_equal(oldP[fixed],newP[fixed])
  assert np.array_equal(array(old,n,'NORMAL')[fixed],array(new,n,'NORMAL')[fixed])
  proof[n]={'native_topology':t1,'fixed_exact_vertices':int(len(fixed)),'position_moved':int(np.any(newP!=oldP,axis=1).sum()),'max_move_mm':float(np.linalg.norm(newP-oldP,axis=1).max()*1000)}
assert total0==total==59960
poses=[(None,0),('Willow_idle_turn_demo',1),('Willow_idle_turn_demo',3),('Shared hand flex diagnostic',.6)]
poseproof={}
rest=pose(new,None,0)
def gap(P,Q):return float(np.linalg.norm(P-Q,axis=1).max()*1000)
for clip,t in poses:
 X,Y=pose(old,clip,t),pose(new,clip,t);assert X.keys()==Y.keys()
 for n in X:
  if n not in sel:assert np.array_equal(X[n].points,Y[n].points)and np.array_equal(X[n].triangles,Y[n].triangles),(n,clip,t)
  else:
   fixed=np.r_[np.arange(18),np.arange(144,178),np.arange(304,320)]if n.startswith('coat sleeve') else np.r_[np.arange(16),np.arange(112,144),np.arange(240,256)]
   assert np.array_equal(X[n].points[fixed],Y[n].points[fixed])
 state={}
 for s in ['R','L']:
  C=f'off-shoulder turned collar {s}/0';S=f'coat sleeve {s}/0';U=f'turned sleeve cuff {s}/0'
  # Exact actual chart seam adjacency as native P, both physical shell layers.
  oldG=[gap(X[C].points[36:54],X[S].points[:18]),gap(X[C].points[90:108],X[S].points[160:178]),gap(X[S].points[144:160],X[U].points[:16]),gap(X[S].points[304:320],X[U].points[128:144])]
  newG=[gap(Y[C].points[36:54],Y[S].points[:18]),gap(Y[C].points[90:108],Y[S].points[160:178]),gap(Y[S].points[144:160],Y[U].points[:16]),gap(Y[S].points[304:320],Y[U].points[128:144])]
  assert oldG==newG
  state[s]={'seamGapMm_old':oldG,'seamGapMm_new':newG,'sleeve_actual_max_pose_move_mm':gap(Y[S].points,rest[S].points),'cuff_actual_max_pose_move_mm':gap(Y[U].points,rest[U].points)}
 poseproof[f'{clip or "rest"}@{t}']=state
b=json.load(open(D/'sleeve/baseline-contact.json'))['pose_results'];a=json.load(open(D/'sleeve/v6b-contacts.json'))['pose_results']
gates={};inherited=[]
for key,q in a.items():
 X={(r['a'],r['b']):r['count']for r in b[key]['pairs']};Y={(r['a'],r['b']):r['count']for r in q['pairs']}
 reg=[];own=[]
 for x in sorted(X.keys()|Y.keys()):
  if x[1].startswith(('long coat tail','coat visible hem')) and x[0].split(' ')[-1][0]==(x[1].split(' ')[-1][0]):
   own.append([*x,X.get(x,0),Y.get(x,0)])
  elif Y.get(x,0)>X.get(x,0):reg.append([*x,X.get(x,0),Y.get(x,0)])
  if Y.get(x,0)>0:inherited.append([key,*x,Y[x]])
 assert not reg,(key,reg)
 assert all(v==0 for v in q['self'].values())
 assert not any(q['counts'].get(x,0)for x in ['hair','body/hand','same sleeve attachment','opposite sleeve'])
 gates[key]={'nonowner_pair_increase':reg,'own_tail_hem_report':own,'other_counts_old':b[key]['counts'],'other_counts_new':q['counts']}
result={'source':sha(D/'run/willow-r2-v5b.glb'),'candidate':sha(D/'sleeve/willow-v6b.glb'),'whole_active_triangles':total,'active_parts':len(A),'unchanged_parts':len(A)-len(sel),'all_original_buffer_prefix_exact':True,'skin_scene_material_animation_and_all_nonP/N_exact':True,'editedPartTopology':proof,'posedUnchangedAndSeams':poseproof,'allStrictPrespecifiedContactGates':True,'contactGates':gates,'remainingInheritedOrOwnedCrossingGroups':inherited}
(D/'sleeve/v6b-native-proof.json').write_text(json.dumps(result,indent=2))
print(json.dumps({k:v for k,v in result.items()if k not in ['remainingInheritedOrOwnedCrossingGroups','contactGates']},indent=2))
