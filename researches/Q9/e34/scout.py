"""Read-only exact native source pose/skin qualification; no candidate and no held geometry."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
from scipy.spatial.transform import Rotation
C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');D=Path(__file__).resolve().parent;sys.path.insert(0,str(C/'base/qa'))
from posed_glb import PosedGLB
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def matrix(g,skin,place):
 return np.array([place[i]for i in skin['joints']])@g.array(skin['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1)
def axis_angle(R,axis):
 # Swing-twist decomposition about a source-known bind-space bone axis.
 q=Rotation.from_matrix(R).as_quat();v=q[:3]@axis;w=q[3]
 length=np.hypot(v,w)
 if length<1e-10:return None,None
 ang=np.rad2deg(2*np.arctan2(v/length,w/length));ang=(ang+180)%360-180
 swing=Rotation.from_matrix(R@Rotation.from_rotvec(axis*(-np.deg2rad(ang))).as_matrix()).magnitude()*180/np.pi
 return float(ang),float(swing)
recs={}
for role,p,owners,clipnames in [
 ('Pilot',C/'dist/pilot/anime-pilot-quad.glb',['Torso/0'],['Idle_Loop','Stroll_Loop','Walk_Loop','Trot_Loop','Jog_Loop','Run_Loop','Sprint_Loop','Lean_None','Lean_Ahead','Lean_Back','Bank_None','Bank_Left','Bank_Right','Drift','Jump_Start','Jump_Loop','Jump_Land','Dash','Guard','Run_Guard','Helm_Loop','Helm_Left','Helm_Right','Idle_Glove','Idle_Look']),
 ('Willow',C/'dist/willow/willow-wardrobe.glb',['Hands - articulated fingers/0','Bishop sleeve l/0','Bishop sleeve r/0','Gathered linen cuff l/0','Gathered linen cuff r/0','Sleeve tuck l0/0','Sleeve tuck r0/0'],['standing','stride','greet','offer','Cloth turn and rest'])]:
 g=PosedGLB(p);surf={n:(i,q)for i,k,n,q in g.surfaces()};rest=g.world();print('\n',role,sha(p))
 rec={'source_sha256':sha(p),'owners':len(surf),'authored_clips':{},'mixed_weights':{}}
 for side in ('l','r'):
  # one actual physical forearm axis from bone pivot positions, known source rig, not fitted.
  names={n.get('name'):i for i,n in enumerate(g.nodes)}
  ni,nj=names['lowerarm_'+side],names['hand_'+side];axis=rest[nj][:3,3]-rest[ni][:3,3];axis/=np.linalg.norm(axis)
  # Actual skin matrices consistent across the native owners; inspect each skin, not assume.
  allskins={};counts={}
  for name in owners:
   i,q=surf[name];skin=g.doc['skins'][g.nodes[i]['skin']];at=q['attributes'];jn=skin['joints']
   if ni not in jn or nj not in jn:continue
   sets=range(sum(k.startswith('JOINTS_')for k in at));js=np.hstack([g.array(at[f'JOINTS_{x}'])for x in sets]).astype(int);ws=np.hstack([g.array(at[f'WEIGHTS_{x}'])for x in sets]);ws/=ws.sum(1,keepdims=True)
   a=np.sum(ws*(js==jn.index(ni)),axis=1);b=np.sum(ws*(js==jn.index(nj)),axis=1)
   elig=(a>1e-6)&(b>1e-6)&(a+b>1-1e-6)
   mixed=elig&(np.minimum(a,b)>=.075)
   if elig.any():counts[name]={'actual_exact_two_bone_mixed_rows':int(elig.sum()),'strong_mixed_rows':int(mixed.sum()),'strong_mixed_weight_p95':float(np.percentile(np.minimum(a,b)[mixed],95))if mixed.any()else 0,'skin':g.nodes[i]['skin']}
   allskins[g.nodes[i]['skin']]=skin
  main=next(iter(allskins.values()));ii,jj=main['joints'].index(ni),main['joints'].index(nj)
  rec['mixed_weights'][side]={'known_forearm_bind_axis_world':axis.tolist(),'owner_rows':counts,'joint_indices':[ni,nj]}
  for cn in clipnames:
   tm=g.clip_keys(cn);tall=[]
   for t in tm:
    pose=g.world(moved=g._at_time(cn,float(t)));M=matrix(g,main,pose)
    aa,bb=M[ii,:3,:3],M[jj,:3,:3]
    rig=max(float(np.max(np.abs(np.linalg.svd(z,compute_uv=False)-1)))for z in (aa,bb))
    diff=max(float(np.max(np.abs(matrix(g,sk,pose)[[sk['joints'].index(ni),sk['joints'].index(nj)]]-M[[ii,jj]])))for sk in allskins.values())
    R=Rotation.from_matrix(aa).as_matrix().T@Rotation.from_matrix(bb).as_matrix()
    angle,swing=axis_angle(R,axis)
    tall.append({'time':float(t),'twist_deg':angle,'swing_deg':swing,'rigid_deviation':rig,'native_owner_skin_matrix_max_difference':diff})
   qualified=[z for z in tall if z['twist_deg'] is not None and abs(z['twist_deg'])>=35 and z['swing_deg']<=45 and z['rigid_deviation']<1e-4 and z['native_owner_skin_matrix_max_difference']<1e-5]
   maxr=max(tall,key=lambda z:abs(z['twist_deg'] or 0));rec['authored_clips'].setdefault(cn,{})[side]={'key_count':len(tall),'max_twist':maxr,'qualified_keys':qualified,'max_rigid_deviation':max(z['rigid_deviation']for z in tall),'max_owner_matrix_difference':max(z['native_owner_skin_matrix_max_difference']for z in tall)}
   if abs(maxr['twist_deg']or 0)>15 or qualified:print(side,cn,'twist/swing',round(maxr['twist_deg'],2),round(maxr['swing_deg'],2),'t',round(maxr['time'],3),'rigidity',maxr['rigid_deviation'],'owner diff',maxr['native_owner_skin_matrix_max_difference'],'qualified',len(qualified))
 recs[role]=rec
(D/'actual-source-twist-census.json').write_text(json.dumps(recs,indent=2)+'\n')
