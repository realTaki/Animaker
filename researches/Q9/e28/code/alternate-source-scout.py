"""Only source-side eligibility inventory for same-sized actual alternatives, no reduced candidates or held poses."""
from pathlib import Path
import numpy as np,json
from collections import defaultdict
D=Path(__file__).resolve().parent;scout=Path(__import__('os').environ['ANIMAKE_SEAM_SCOUT']);q=np.load(__import__('os').environ['ANIMAKE_NATIVE_HAIR_NPZ']);paths=json.load(open(scout/'private-seam-inventory.json'))['paths'];P=q['P'];P0=q['original_P'];F=q['F'];J=q['J'];W=q['W'];DW=q['denseW'];U=q['U'];L=q['physical_label'];V,iv=np.unique(P0,axis=0,return_inverse=True)
E=np.sort(np.stack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]],1).reshape(-1,2),axis=1);re,ri,rc=np.unique(E,axis=0,return_counts=True,return_inverse=True);faces=np.repeat(np.arange(len(F)),3);rawlookup={tuple(e):int(faces[np.flatnonzero(ri==i)[0]])for i,e in enumerate(re)if rc[i]==1};d=defaultdict(list)
for e in re[rc==1]:d[tuple(sorted(iv[e]))].append(e)
NF=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]);NF/=np.maximum(np.linalg.norm(NF,axis=1,keepdims=True),1e-30)
out=[];valid={}
for r in sorted(paths,key=lambda x:x['ID']):
 k=r['ID'];p=r['private_indices']
 if r['stations']!=25 or k==61 or len(r['native_masses'])!=1 or r['native_masses'][0]==3:continue
 seq=[[],[]];sf=[[],[]];ok=True
 for i,(u,v)in enumerate(zip(p[:-1],p[1:])):
  aa=[a if iv[a[0]]==u else a[::-1]for a in d[tuple(sorted((u,v)))]]
  if len(aa)!=2:ok=False;break
  if i==0:aa=sorted(aa,key=lambda e:tuple(e))
  else:
   perm=[0,1]if aa[0][0]==seq[0][-1]and aa[1][0]==seq[1][-1]else [1,0]if aa[1][0]==seq[0][-1]and aa[0][0]==seq[1][-1]else None
   if perm is None:ok=False;break
   aa=[aa[z]for z in perm]
  for s,a in enumerate(aa):
   if i==0:seq[s].append(int(a[0]))
   seq[s].append(int(a[1]));sf[s].append(rawlookup[tuple(sorted(a))])
 if not ok:continue
 a,b=map(np.asarray,seq);assert np.array_equal(P[a],P[b])and np.array_equal(DW[a],DW[b])
 def an(f):return np.degrees(np.arccos(np.clip(np.sum(NF[f[:-1]]*NF[f[1:]],axis=1),-1,1)))
 al,ar=an(sf[0]),an(sf[1]);v=al-ar;qual=float(np.mean(abs(v)))>=1 and np.sum(abs(v)>5)>=2 and np.any(v>1)and np.any(v<-1);joint_names=q['joint_names'][np.where(DW[a].max(0)>.05)[0]].tolist()
 row={'path':k,'mass':r['native_masses'][0],'stations':len(a),'actual_face_turn_mean_abs_deg':float(np.abs(v).mean()),'actual_opposed_counts':[int((v>1).sum()),int((v<-1).sum())],'actual_gt5_diff_count':int((np.abs(v)>5).sum()),'original_raw_J_W_exact':bool(np.array_equal(J[a],J[b])and np.array_equal(W[a],W[b])),'native_active_joint_names':joint_names,'same_source_gate_opposed':bool(qual)}
 out.append(row)
 if qual:valid[f'id{k}a']=a;valid[f'id{k}b']=b
Path('alternate-source-only.json').write_text(json.dumps(out,indent=2));np.savez_compressed('alternate-private-seam-chains.npz',**valid);print(json.dumps(out,indent=2))
