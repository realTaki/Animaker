"""Read exact actual CC0 native seam chains, no reduced station roster or held pose."""
from pathlib import Path
import sys,io,json,hashlib,time
import numpy as np
from PIL import Image
D=Path(__file__).resolve().parent;qa=Path(__import__('os').environ['ANIMAKE_QA']);sys.path.insert(0,str(qa));from posed_glb import PosedGLB
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
SRC=Path(__import__('os').environ['ANIMAKE_AKANE_VRM']);assert sha(SRC)=='68e1b0b1393af9010762dcea2aaa037a92cc4bb6e1c501b8929e45aa99db4409';scout=Path(__import__('os').environ['ANIMAKE_SEAM_SCOUT']);assert sha(scout/'source-scout.sha256')=='6f47eba4ff4a553e746d7d59f22658a4d51bd41ceb1b3ea363aca5d4e8d18b2a'
q=np.load(__import__('os').environ['ANIMAKE_NATIVE_HAIR_NPZ']);paths=np.load(D/'alternate-private-seam-chains.npz');P=q['P'];P0=q['original_P'];F=q['F'];J=q['J'];W=q['W'];DW=q['denseW'];U=q['U'];L=q['physical_label'];N=q['N'];srcraw=q['source_raw_index']
m=PosedGLB(SRC);mat=m.doc['materials'][1];t=mat['pbrMetallicRoughness']['baseColorTexture'];tex=m.doc['textures'][t['index']];im=m.doc['images'][tex['source']];bv=m.doc['bufferViews'][im['bufferView']];o=bv.get('byteOffset',0);size=Image.open(io.BytesIO(bytes(m.file.bin[o:o+bv['byteLength']]))).size
v,iv=np.unique(P0,axis=0,return_inverse=True);E=np.sort(np.stack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]],1).reshape(-1,2),axis=1);re,ri,rc=np.unique(E,axis=0,return_counts=True,return_inverse=True);faces=np.repeat(np.arange(len(F)),3);rawlookup={tuple(e):int(faces[np.flatnonzero(ri==i)[0]])for i,e in enumerate(re)if rc[i]==1};GE=np.sort(iv[E],axis=1);ge,gc=np.unique(GE,axis=0,return_counts=True);gl={tuple(e):int(n)for e,n in zip(ge,gc)}
NF=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]);NF/=np.maximum(np.linalg.norm(NF,axis=1,keepdims=True),1e-30)
st=time.monotonic();out=[];pr=D/'source-private';pr.mkdir(exist_ok=True)
for k,n,K,mass in [(64,25,13,12)]:
 a=paths[f'id{k}a'];b=paths[f'id{k}b'];assert len(a)==len(b)==n;assert len(np.unique(a))==len(np.unique(b))==n
 pf=[];seam_ge=[]
 for z in [a,b]:
  e=np.sort(np.stack([z[:-1],z[1:]],1),axis=1);p=np.array([rawlookup.get(tuple(y),-1)for y in e]);pf.append(p);seam_ge.append(np.array([gl.get(tuple(sorted(iv[x])),0)for x in e]))
 def angle(f):
  d=np.degrees(np.arccos(np.clip((NF[f[:-1]]*NF[f[1:]]).sum(1),-1,1)));return np.r_[0.,d,0.]
 fa,fb=pf;A=angle(fa);B=angle(fb);d=A-B;common=np.array_equal(P[a],P[b])and np.array_equal(P0[a],P0[b])and np.array_equal(DW[a],DW[b]);arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(P[a]*1000,axis=0),axis=1))];uvseam=not np.array_equal(U[a],U[b]);raw_slots_equal=np.array_equal(J[a],J[b])and np.array_equal(W[a],W[b])
 qual={'exact_native_same_physical_rest_and_dense_influences':common,'raw_original_two_unique_source_boundary_incidence':bool(np.all(fa>=0)and np.all(fb>=0)and len(set(fa))==n-1 and len(set(fb))==n-1 and np.all(np.asarray(seam_ge)==2)and np.array_equal(iv[a],iv[b])and np.all(fa!=fb)),'actual_UV_sides_distinct':uvseam,'actual_nonbranching_distinct_positive_arc':bool(len(np.unique(iv[a]))==n and np.all(np.diff(arc)>0)),'actual_opposed_side_turn_salience':bool(np.abs(d[1:-1]).mean()>=1 and np.sum(np.abs(d[1:-1])>5)>=2 and (d[1:-1]>1).any()and(d[1:-1]<-1).any())}
 assert np.all(L[np.r_[fa,fb]]==mass)
 np.savez_compressed(pr/f'path{k}-source.npz',a=a,b=b,arc_mm=arc,P_mm=np.stack([P[a],P[b]])*1000,original_P=np.stack([P0[a],P0[b]]),J=np.stack([J[a],J[b]]),W=np.stack([W[a],W[b]]),denseW=np.stack([DW[a],DW[b]]),UV=np.stack([U[a],U[b]]),UV_texel=np.stack([U[a],U[b]])*np.asarray(size)[None,None,:],face_turn_deg=np.stack([A,B]),native_raw_source_index=np.stack([srcraw[a],srcraw[b]]),mass=mass,K=K,n=n)
 out.append({'path':k,'native_mass':mass,'N':n,'K_per_side':K,'source_length_mm':float(arc[-1]),'source_raw_J_W_slots_exact_pair':raw_slots_equal,'side_mean_interior_face_turn_deg':[float(A[1:-1].mean()),float(B[1:-1].mean())],'mean_abs_side_turn_difference_deg':float(np.abs(d[1:-1]).mean()),'opposed_turn_gt_1deg_count':[int((d[1:-1]>1).sum()),int((d[1:-1]<-1).sum())],'absolute_diff_gt5deg':int((np.abs(d[1:-1])>5).sum()),'native_texture_size_px':list(size),'gates':qual,'passed':all(qual.values()),'private_actual_source_attributes_sha256':sha(pr/f'path{k}-source.npz')})
print(json.dumps(out,indent=2));receipt={'source_sha256':sha(SRC),'actual_source_path_qualification':out,'passed':all(x['passed']for x in out),'qualification_wall_seconds':time.monotonic()-st};(D/'alternate-qualification.json').write_text(json.dumps(receipt,indent=2))
