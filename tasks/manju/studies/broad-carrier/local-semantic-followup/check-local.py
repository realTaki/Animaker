"""Independent binary readback within author, exact same indexed C0/C1 low and
CC1 mesh, unchanged outside support and fixed physical face-angle IDs."""
from pathlib import Path
import os,sys,importlib.util,json,hashlib,collections
import numpy as np
D=Path(__file__).resolve().parent;PARENT=Path(os.environ.get('MANJU_C0_DIR',str(D.parent))).resolve()
spec=importlib.util.spec_from_file_location('direct',PARENT/'direct-physical.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
old=np.load(PARENT/'native-mesh.npz');new=np.load(D/'C1-mesh.npz');fit=json.loads((D/'fit-receipt.json').read_text())
out={}
for k,p0,p1,q in [('low',PARENT/'native-low.glb',D/'C1-low.glb',old['lowQ']),('CC1',PARENT/'native-cc1.glb',D/'C1-cc1.glb',old['evalQ'])]:
 P,F,N=m.read(p0);V,T,Dn=m.read(p1);assert np.array_equal(F,T)
 assert np.array_equal(V,new['lowP' if k=='low' else 'evalP'].astype(float));assert np.array_equal(P,old['lowP' if k=='low' else 'evalP'].astype(float))
 assert np.array_equal(q,new['lowQ' if k=='low' else 'evalQ'])
 r=m.analyze(p1,q);r['oldSubjectSHA256']=hashlib.sha256(p0.read_bytes()).hexdigest()
 changed=np.any(P!=V,axis=1);faces=np.any(changed[F],axis=1)
 a=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]);b=np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]]);d=np.sum(a*b,axis=1)/np.maximum(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1),1e-25)
 E=collections.defaultdict(list)
 for i,f in enumerate(F):
  for u,v in zip(f,np.roll(f,-1)):E[tuple(sorted((int(u),int(v))))].append(i)
 e=np.array([k for k,v in E.items()if len(v)==2]);adj=np.array([v for k,v in E.items()if len(v)==2]);pos=P[e].mean(1);throat=(pos[:,1]<.13)&(pos[:,1]>-.03)&(pos[:,2]>.04)
 def angles(N):
  n=N/np.maximum(np.linalg.norm(N,axis=1,keepdims=True),1e-25)
  return np.degrees(np.arccos(np.clip(np.sum(n[adj[:,0]]*n[adj[:,1]],axis=1),-1,1)))
 da=angles(a);db=angles(b)
 r.update({'actualIndexAndQExact':True,'actualMovedRows':int(changed.sum()),'actualChangedFaces':int(faces.sum()),'maxDisplacementH':float(np.linalg.norm(V-P,axis=1).max()),'minChangedFaceNormalDot':float(d[faces].min()),'changedFacesFlipped':int((d[faces]<=0).sum()),'fixedC0ThroatEdgeIDs':e[throat].tolist(),'fixedC0ThroatEdgeCount':int(throat.sum()),'fixedC0ThroatP95':[float(np.percentile(da[throat],95)),float(np.percentile(db[throat],95))],'fixedC0ThroatAbove40':[int((da[throat]>40).sum()),int((db[throat]>40).sum())],'newAbove40OutsideFixedThroat':int(((da<=40)&(db>40)&~throat).sum()),'outsideFixedThroatAbove40':[int((da[~throat]>40).sum()),int((db[~throat]>40).sum())]})
 if k=='low':
  allow=np.zeros(len(P),bool);allow[fit['lowAllowedIDs']]=True;assert not changed[~allow].any();r['actualProtectedLowRows']=int((~allow).sum());r['outsideAllowedLowExact']=True
  neck=np.array(json.loads((PARENT/'low-cage.json').read_text())['neckBoundaryIDs']);assert np.array_equal(V[neck],P[neck]);r['fixedNeckBaseExact']=True
 out[k]=r;print(k,r['actualMovedRows'],r['strictNoncoplanarPairs'],r['degenerate'],r['wrongOrNonmanifold'],'flip',r['changedFacesFlipped'],'throat',r['fixedC0ThroatP95'],r['fixedC0ThroatAbove40'],'new outside',r['newAbove40OutsideFixedThroat'],flush=True)
(D/'physical-receipt.json').write_text(json.dumps(out,indent=2)+'\n')
