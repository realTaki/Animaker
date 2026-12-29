"""Real known body-derived offset A/B, same measured magnitude; no original garment source P in fit."""
from pathlib import Path
import numpy as np,collections,json,hashlib,time
D=Path(__file__).resolve().parent;BASE=Path('${ANIMAKE_PRIOR_GARMENT_STUDY}')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def norm(v):return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-15)
def prepare():
 # This reads known actual BODY only from native archive. Never reads any Socks original array or evaluator map.
 a=np.load(BASE/'private-native-source.npz');P=a['SiroinoSotai_PC_P'];F=a['SiroinoSotai_PC_F'];N=a['SiroinoSotai_PC_N'];J=a['SiroinoSotai_PC_J'];W=a['SiroinoSotai_PC_W'];marked=np.load(D/'private-sock-observations.npz')
 selection=(P[:,0]>0)&(P[:,1]>.282)&(P[:,1]<.572);ids=np.flatnonzero(selection);fi=np.flatnonzero(selection[F].all(1));f=np.searchsorted(ids,F[fi]);assert len(ids)==466 and len(f)==897
 n=np.zeros_like(P)
 for i in range(3):np.add.at(n,F[:,i],N[:,i])
 n=norm(n)[ids];p=P[ids];bone=a['bones'].tolist();j=a['bind'][[bone.index(m)for m in ('Foot_L','LowerLeg_L','UpperLeg_L')],:3,3];cx=np.interp(p[:,1],j[:,1],j[:,0]);cz=np.interp(p[:,1],j[:,1],j[:,2]);v=norm(np.c_[p[:,0]-cx,np.zeros(len(p)),p[:,2]-cz]);u=(np.arctan2(v[:,2],v[:,0])/(2*np.pi)+1)%1;t=(p[:,1]-.282)/(.572-.282);uv=np.stack((u,t),axis=1)[f];uv[:,:,0]=uv[:,:1,0]+((uv[:,:,0]-uv[:,:1,0]+.5)%1-.5)
 E=collections.Counter(tuple(sorted((int(i),int(j))))for z in f for i,j in zip(z,np.roll(z,-1)));rim=np.unique([ed for ed,k in E.items()if k==1]);assert len(rim)==35
 mk=np.searchsorted(ids,marked['body_ids']);assert np.array_equal(ids[mk],marked['body_ids'])and len(mk)==59
 q={'P':p,'F':f,'N':n,'radial':v,'J':J[ids],'W':W[ids],'UV':uv[:,:,None,:],'ids':ids,'face_ids':fi,'rim':rim,'marker_ix':mk,'marker_point':marked['point'],'bones':a['bones'],'bind':a['bind'],'parent':a['parent']}
 np.savez_compressed(D/'private-fit-input.npz',**q)
 r={'sha256':sha(D/'private-fit-input.npz'),'keys':sorted(q),'body_conditioned_V':len(p),'body_conditioned_T':len(f),'rim':len(rim),'actual_observed_markers':len(mk),'source_target_excluded':True,'known_body_weights_exact_input':True}
 (D/'fit-input-receipt.json').write_text(json.dumps(r,indent=2)+'\n')
def main():
 d=np.load(D/'private-fit-input.npz');assert set(d.files)=={'P','F','N','radial','J','W','UV','ids','face_ids','rim','marker_ix','marker_point','bones','bind','parent'}
 P=d['P'];m=d['marker_ix'];target=d['marker_point'];margin=float(np.median(np.linalg.norm(target-P[m],axis=1)));out={'shared_scalar_m':margin,'training_markers':len(m),'scope':'Same median observed body-to-garment distance for A radial and B known original body stored normal; no target hidden P, no separate amplitude choice.'}
 for k,name in (('A','radial'),('B','N')):
  c=time.perf_counter();p=P+margin*d[name];ms=float(time.perf_counter()-c);e=np.linalg.norm(p[m]-target,axis=1)*1000;np.savez_compressed(D/f'private-{k}.npz',P=p)
  out[k]={'marker_RMS_mm':float(np.sqrt(np.mean(e*e))),'marker_max_mm':float(e.max()),'construct_s':ms,'V':len(p),'T':len(d['F'])}
 (D/'fit-receipt.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':
 import sys
 if '--prepare'in sys.argv:prepare()
 else:main()
