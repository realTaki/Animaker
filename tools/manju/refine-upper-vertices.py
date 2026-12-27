"""A second sculpt level: restore crown and small upper face forms that
coarse subdivision smooths away, as explicit XYZ vertex data. Keep the
directly observed lower neck sculpture untouched. No image-dependent
runtime pose, no camera-dependent vertex fixes.
"""
import argparse,json,base64
from pathlib import Path
from scipy.spatial import cKDTree
import numpy as np
p=argparse.ArgumentParser();p.add_argument('inputs',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
target=np.fromfile(a.inputs/'accepted-upper-reference.f32',dtype='<f4').reshape(-1,3).astype(float);faces=np.fromfile(a.inputs/'accepted-upper-indices.u32',dtype='<u4').reshape(-1,3)
tree=cKDTree(target);vf=[[] for _ in range(len(target))]
for i,f in enumerate(faces):
 for j in f:vf[j].append(i)
tri=target[faces]
def closest(p,T):
 A,B,C=T[:,0],T[:,1],T[:,2];ab=B-A;ac=C-A;d=p-A
 aa=np.sum(ab*ab,axis=1);bb=np.sum(ab*ac,axis=1);cc=np.sum(ac*ac,axis=1);da=np.sum(d*ab,axis=1);db=np.sum(d*ac,axis=1);den=aa*cc-bb*bb;ok=abs(den)>1e-16;u=np.zeros(len(T));v=np.zeros(len(T));u[ok]=(cc[ok]*da[ok]-bb[ok]*db[ok])/den[ok];v[ok]=(aa[ok]*db[ok]-bb[ok]*da[ok])/den[ok]
 proj=A+u[:,None]*ab+v[:,None]*ac;dist=np.sum((proj-p)**2,axis=1);dist[(~ok)|(u<0)|(v<0)|(u+v>1)]=np.inf
 pts=[proj];dists=[dist]
 for x,y in [(A,B),(B,C),(C,A)]:
  e=y-x;k=np.sum((p-x)*e,axis=1)/np.maximum(np.sum(e*e,axis=1),1e-12);q=x+np.clip(k,0,1)[:,None]*e;pts.append(q);dists.append(np.sum((q-p)**2,axis=1))
 ww=np.concatenate(pts);dd=np.concatenate(dists);return ww[np.argmin(dd)]
report={};assets={}
for key in ['seed','direct']:
 raw=json.load(open(a.inputs/(key+'-level2.json')));P=np.asarray(raw['vertices']);V=P.copy()
 for i,v in enumerate(P):
  t=np.clip((v[1]-.17)/.065,0,1);t=t*t*(3-2*t)
  if t==0:continue
  _,ids=tree.query(v,k=12);js=sorted(set(j for k in ids for j in vf[k]));q=closest(v,tri[js]);V[i]=v+t*(q-v)
 # Symmetry is a property of the asset rather than a per-view effect.
 mirror=P.copy();mirror[:,0]*=-1;dist,idx=cKDTree(P).query(mirror,k=1)
 for i,j in enumerate(idx):
  if j<i or dist[i]>1e-5 or min(P[i,1],P[j,1])<.165:continue
  x=(V[i,0]-V[j,0])/2;yz=(V[i,1:]+V[j,1:])/2;V[i]=[x,*yz];V[j]=[-x,*yz]
 delta=np.linalg.norm(V-P,axis=1)
 # No changes in the measured neck rows; those belong to the first-stage
 # explicit vertex sculpture and are not overwritten by upper detail.
 assert np.max(delta[P[:,1]<.165],initial=0)<1e-6
 assets[key]=base64.b64encode(V.astype('<f4').tobytes()).decode()
 report[key]={'vertices':len(V),'modified':int(np.count_nonzero(delta>1e-6)),'max_shift_H':float(delta.max()),'mean_shift_H':float(delta.mean()),'untouched_neck_vertices':int(np.count_nonzero(P[:,1]<.165))}
(a.out/'refined-positions.mjs').write_text('// Explicit step-2 artist-editable XYZ data, little-endian float32. No reference pixels or generator needed.\nexport const REFINED_POSITIONS = '+json.dumps(assets,separators=(',',':'))+';\n')
(a.out/'report.json').write_text(json.dumps(report,indent=2));print(report)
