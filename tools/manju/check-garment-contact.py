"""Strict cross-mesh hair/actual garment contact diagnostic in the posterior
shoulder/body domain. Distinct meshes do not share topology IDs. No visual
mask, no angle-dependent geometry, no allowance for unseen interpenetration.
Prior contacts are retained with full tuple identity; report new/removed."""
import argparse,json,sys
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.spatial import cKDTree
p=argparse.ArgumentParser();p.add_argument('hair',type=Path);p.add_argument('garment',type=Path);p.add_argument('out',type=Path);p.add_argument('--baseline',type=Path);p.add_argument('--check',action='store_true');a=p.parse_args()
root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root/'base/qa'));from strict_crossing_gate import penetrating
D=json.loads(a.hair.read_text());G=json.loads(a.garment.read_text())
def region(t):return (t[:,:,1].min(1)<.13)&(t[:,:,1].max(1)>-1.30)&(t[:,:,2].min(1)<.10)
cloth=[];clothnames=[];clothids=[]
for g in G:
 P=np.array(g['P'],float);F=np.array(g['F'],int);T=P[F];m=region(T);cloth.append(T[m]);clothnames.extend([g['name']]*int(m.sum()));clothids.extend(np.flatnonzero(m).tolist())
C=np.concatenate(cloth);ctr=C.mean(1);radius=np.linalg.norm(C-ctr[:,None],axis=2).max(1);tree=cKDTree(ctr);lo=C.min(1);hi=C.max(1);rmax=float(radius.max())
hits=[]
for name,v,f in zip(D['names'],D['P'],D['F']):
 if name=='closed scalp root cap':continue
 P=np.array(v,float);F=np.array(f,int);T=P[F];m=region(T);ids=np.flatnonzero(m);T=T[m]
 if not len(T):continue
 tc=T.mean(1);tr=np.linalg.norm(T-tc[:,None],axis=2).max(1);tl=T.min(1);th=T.max(1);ii=[];jj=[]
 for k,c in enumerate(tc):
  cand=np.asarray(tree.query_ball_point(c,float(tr[k]+rmax+1e-12)),dtype=int)
  if not cand.size:continue
  keep=(np.linalg.norm(ctr[cand]-c,axis=1)<=tr[k]+radius[cand]+1e-12)&((hi[cand]>=tl[k])&(lo[cand]<=th[k])).all(1);can=cand[keep];ii.extend([k]*len(can));jj.extend(can.tolist())
 if not ii:continue
 ii=np.array(ii);jj=np.array(jj);q=penetrating(T[ii],C[jj])|penetrating(C[jj],T[ii])
 for i,j in zip(ii[q],jj[q]):hits.append([name,int(ids[i]),clothnames[j],clothids[j]])
hits.sort();counter=Counter(t[0] for t in hits);bycloth=Counter(t[2] for t in hits);out={'strict_pairs':len(hits),'hair_parts':dict(counter),'garment_parts':dict(bycloth),'scope':'Actual named primary garment surfaces and actual physical ribbons; y−1.30..+.13, z<.10 (triangle intersects region bound), excludes scalp, seams/outline; exact non-coplanar triangle penetration only','contacts':hits}
if a.baseline:
 old=json.loads(a.baseline.read_text());prev=set(map(tuple,old['contacts']));new=set(map(tuple,hits));out.update(retained=len(prev&new),added=len(new-prev),removed=len(prev-new),new_contacts=sorted(new-prev))
a.out.write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items() if k not in ['contacts','new_contacts']},indent=2))
if a.check and (not a.baseline or out['added']):sys.exit(1)
