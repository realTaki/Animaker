"""Same old endpoint QEM; replace only blanket hand/foot lock with fixed anatomical mask."""
import sys,json,hashlib,time
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent;O=Path(sys.argv[1]);sys.path.insert(0,str(O))
from reduce import repair,locked,reduce,region_ids,topo
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,obj):p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def unit(x):return x/max(np.linalg.norm(x),1e-30)
def policy(a,W,rep):
 P=a['P'];F=a['F'];B=a['bind'];names=a['joints'].tolist()
 normal_protect=np.zeros(len(P),bool)
 rads={'LowerArm':.045,'Hand':.04,'LowerLeg':.065,'Foot':.045,'UpperArm':.035,'UpperLeg':.055,'Neck':.027}
 for z,rad in rads.items():
  for q in ([z]if z=='Neck'else[z+'_L',z+'_R']):normal_protect|=np.linalg.norm(P-B[names.index(q)][:3,3],axis=1)<rad
 art=np.zeros(len(P),bool);tip=np.zeros_like(art);extrema=np.zeros_like(art);sharp=np.zeros_like(art);hu=np.zeros_like(art);fu=np.zeros_like(art);rd=[]
 for side in 'LR':
  digit_idx=[names.index(f+s+'_'+side)for f in ['Index','Middle','Ring','Little','Thumb']for s in ['Proximal','Intermediate','Distal']];hand=names.index('Hand_'+side)
  h=W[:,[hand,*digit_idx]].sum(1)>.2;hu|=h
  footids=[names.index(z+'_'+side)for z in ['Foot','Toe']];f=W[:,footids].sum(1)>.2;fu|=f
  for dig in ['Index','Middle','Ring','Little','Thumb']:
   ids=[names.index(dig+s+'_'+side)for s in ['Proximal','Intermediate','Distal']];q=B[ids,:3,3];T=[unit(q[1]-q[0]),unit(unit(q[1]-q[0])+unit(q[2]-q[1])),unit(q[2]-q[1])];m=W[:,ids].sum(1)>.2;band=[]
   for j in range(3):
    v=P-q[j];ax=v@T[j];rad=np.linalg.norm(v-ax[:,None]*T[j],axis=1);z=m&(np.abs(ax)<=.0025)&(rad<=.014);art|=z;band.append(int(z.sum()))
   ax=(P-q[2])@T[2];end=ax[m].max();z=m&(ax>=end-.0035);tip|=z;rd.append({'side':side,'digit':dig,'joint_band_counts':band,'distal_terminal_vertices':int(z.sum()),'terminal_projection_mm':float(end*1000)})
  footToe=B[footids[1],:3,3];axis=np.array([0.,0.,1.]);v=(P-footToe)@axis;art|=f&(np.abs(v)<=.004)
  end=v[f].max();tip|=f&(v>=end-.004)
  # sole/heel source extrema: exact y minimum and z rear-most 3 mm on each foot.
  tip|=f&((P[:,1]<=P[f,1].min()+.002)|(P[:,2]<=P[f,2].min()+.003))
  for mask,along,U,V in [(h,np.array([1 if side=='L'else -1,0,0]),np.array([0,1,0]),np.array([0,0,1])),(f,np.array([0,0,1]),np.array([1,0,0]),np.array([0,1,0]))]:
   v=P@along;lo=v[mask].min();bins=np.floor((v-lo)/.008+1e-10).astype(int)
   for k in np.unique(bins[mask]):
    ix=np.where(mask&(bins==k))[0]
    for t in np.arange(4)*np.pi/4:
     z=P[ix]@(np.cos(t)*U+np.sin(t)*V);extrema[ix[[int(z.argmin()),int(z.argmax())]]]=True
 # Actual geometric edge dihedral. Restrict to hand/foot, lock both endpoints.
 cr=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]);N=cr/np.maximum(np.linalg.norm(cr,axis=1,keepdims=True),1e-30)
 E=np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]);U,inv,c=np.unique(np.sort(E,axis=1),axis=0,return_inverse=True,return_counts=True)
 ord=np.argsort(inv,kind='stable');starts=np.r_[0,np.cumsum(c)[:-1]];pair=starts[c==2];i=ord[pair]%len(F);j=ord[pair+1]%len(F);u=U[c==2];dots=np.einsum('ij,ij->i',N[i],N[j]);e=u[(dots<=np.cos(np.deg2rad(45)))&np.any((hu|fu)[u],axis=1)];sharp[e.ravel()]=True
 # Original unchanged generic guards.
 k=np.c_[F.ravel(),a['UV'].reshape(-1,8)];cs=np.bincount(np.unique(k,axis=0)[:,0].astype(int),minlength=len(P));seam=cs>1
 bd=np.zeros(len(P),bool);bd[U[c!=2].ravel()]=True
 normal=a['N'].reshape(-1,3);idx=F.ravel();nn=np.zeros_like(P);np.add.at(nn,idx,normal);nn/=np.maximum(np.linalg.norm(nn,axis=1,keepdims=True),1e-30);dot=np.einsum('ij,ij->i',normal/np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-30),nn[idx]);mn=np.ones(len(P));np.minimum.at(mn,idx,dot);split=mn<np.cos(np.radians(5));repair_lock=np.zeros(len(P),bool);repair_lock[[x['source_vertex']for x in rep]]=True
 protect=(normal_protect|art|tip|sharp)[F].any(1);lock=np.zeros(len(P),bool);lock[F[protect].ravel()]=True;lock|=seam|bd|split|repair_lock|extrema
 base_lock,base_protect,oldmeta=locked(a,W,rep)
 same_protect=normal_protect[F].any(1);same_locked=np.zeros(len(P),bool);same_locked[F[same_protect].ravel()]=True;assert np.all(lock[same_locked|seam|bd|split|repair_lock])
 meta={'old':oldmeta,'articulation_seed':int(art.sum()),'terminal_seed':int(tip.sum()),'source_extremum_seed':int(extrema.sum()),'geometric_sharp_seed':int(sharp.sum()),'unmodified_joint_radius_seed':int(normal_protect.sum()),'unchanged_fixed_joint_directed_faces':int(same_protect.sum()),'new_protected_directed_faces':int(protect.sum()),'new_locked_vertices':int(lock.sum()),'old_lock_released':int((base_lock&~lock).sum()),'new_lock_added':int((lock&~base_lock).sum()),'hand_released':int((hu&base_lock&~lock).sum()),'foot_released':int((fu&base_lock&~lock).sum()),'digit_bands':rd,'protected_UV_seams':int(seam.sum()),'protected_normal_splits':int(split.sum()),'protected_boundary_vertices':int(bd.sum()),'optimistic_min_T':len(F)-2*(len(P)-int(lock.sum()))}
 return lock,protect,meta
def main():
 pc=np.load(O/'PC-source-private.npz');W,rep=repair(pc);lock,protect,m=policy(pc,W,rep);print('lock',m,flush=True);save(D/'policy-preflight.json',m)
 out,cts,hist,sec=reduce(pc,W,lock,protect,[12126]);ids,F,num=out[12126];mp={int(x):i for i,x in enumerate(ids)};pf=np.where(protect)[0]
 assert all(i in mp for i in pf)and np.array_equal(F[[mp[i]for i in pf]],pc['F'][pf]);assert np.isin(np.where(lock)[0],np.unique(F)).all()
 q=topo(pc['P'],F);s=topo(pc['P'],pc['F']);assert all(q[k]==s[k]for k in ['boundary','nonmanifold','same_dir_shared','Euler','degenerate','duplicates'])
 np.savez_compressed(D/'C-selection.npz',F=F,source_face_ids=ids,locked=lock,protected_faces=protect,collapse_history=np.array(hist[:num]));r={'scope':'Original endpoint QEM unchanged. Exact prior source with original attribute guards, only protection mask changed.','source_sha256':sha(O/'PC-source-private.npz'),'original_reducer_sha256':sha(O/'reduce.py'),'target':12126,'actual':q,'target_reached':len(F)==12126,'region_faces':region_ids(W,F,pc['joints'].tolist()),'all_protected_directed_faces_exact':True,'all_locked_vertices_retained':True,'collapses':num,'compute_seconds':sec,'rejections':cts,'selection_sha256':sha(D/'C-selection.npz'),'mask':m};save(D/'reduction-receipt.json',r);print(r,flush=True)
if __name__=='__main__':main()
