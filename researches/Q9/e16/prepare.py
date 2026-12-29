import sys,json,hashlib
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent;O=Path(sys.argv[1]);sys.path.insert(0,str(O));from reduce import repair,topo
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def setup():
 a=np.load(D/'PC-source-private.npz');assert sha(D/'PC-source-private.npz')=='0f3c04fd75dedd1685e6710afc5fcc9523c42528750325708332d44f1af488f3';W,rep=repair(a);P,F=a['P'],a['F'];B=a['bind'];names=a['joints'].tolist()
 i,j,k=[names.index(n)for n in ['LowerLeg_L','UpperLeg_L','Foot_L']];center=B[i,:3,3];axis=B[k,:3,3]-B[j,:3,3];axis/=np.linalg.norm(axis);s=(P-center)@axis;r=np.linalg.norm(P-center-s[:,None]*axis,axis=1)
 reg=(W[:,[i,j,k]].sum(1)>.95)&(abs(s)<=.09)&(r<.07);roi=reg[F].all(1);assert roi.sum()==660
 out=~roi;lock=np.zeros(len(P),bool);lock[F[out].ravel()]=True
 U=F.ravel();N=a['N'].reshape(-1,3);seam=np.bincount(np.unique(np.c_[U,a['UV'].reshape(-1,8)],axis=0)[:,0].astype(int),minlength=len(P))>1
 n=np.zeros_like(P);np.add.at(n,U,N);n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-30);dot=np.einsum('ij,ij->i',N/np.maximum(np.linalg.norm(N,axis=1,keepdims=True),1e-30),n[U]);mn=np.ones(len(P));np.minimum.at(mn,U,dot);split=mn<np.cos(np.radians(5))
 e=np.sort(np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]),axis=1);ed,c=np.unique(e,axis=0,return_counts=True);bd=np.zeros(len(P),bool);bd[ed[c!=2].ravel()]=True
 lock|=seam|split|bd;lock[[x['source_vertex']for x in rep]]=True
 extra=reg&(abs(s)<.012);band=extra[F].any(1);lockB=lock.copy();lockB[F[band].ravel()]=True
 # Frame x along anatomical longitudinal direction, +z chosen source global front projected perpendicular.
 z=np.array([0.,0,1.]);z-=axis*(z@axis);z/=np.linalg.norm(z);y=np.cross(z,axis);M=np.stack([axis,y,z],axis=1);assert np.max(abs(M.T@M-np.eye(3)))<1e-10
 np.savez_compressed(D/'masks-private.npz',roi=roi,A_lock=lock,B_lock=lockB,A_protect=out,B_protect=out|band,center=center,frame=M,band=band)
 q={'scope':'Native real rest source mask only; no posed geometry or candidate.','source_sha':sha(D/'PC-source-private.npz'),'original':topo(P,F),'roi_T':int(roi.sum()),'roi_vertices':int(reg.sum()),'source_knee_band_faces':int((roi&band).sum()),'A_free':int((~lock).sum()),'B_free':int((~lockB).sum()),'target_whole_T':16508,'target_local_T':464,'required_collapses':98,'A_protected_faces':int(out.sum()),'B_protected_faces':int((out|band).sum()),'mask_sha':sha(D/'masks-private.npz'),'views':[[25,0],[70,0],[115,0],[160,0],[45,22]],'span_m':.24,'resolution':512,'native_clip':{'axis':'LowerLeg_L local +X','knots_s':[0,.3,.6,.9,1.1,2.2],'angles_deg':[0,30,60,90,110,0]}}
 (D/'preflight.json').write_text(json.dumps(q,indent=2)+'\n');print(q)
if __name__=='__main__':setup()
