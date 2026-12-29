from pathlib import Path
import os
import sys,json
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
R=Path(os.environ['ANIMAKE_REPO']).resolve();sys.path.insert(0,str(R/'base/qa'));from posed_glb import PosedGLB
m=PosedGLB(os.environ['ANIMAKE_AKANE_VRM']);parts={a.name:a for a in m.parts()};allarr={};result={}
for n,j,name,r in m.surfaces():
 mat=r['material'];v=parts[name].points;F=parts[name].triangles;u=np.unique(F);v,fv=np.unique(v[u],axis=0,return_inverse=True);f=fv[np.searchsorted(u,F)];E=np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]);nc,l=connected_components(coo_matrix((np.ones(len(E)),tuple(E.T)),shape=(len(v),len(v))).tocsr(),directed=False);sizes=np.bincount(l[f[:,0]]);o=sorted(range(nc),key=lambda i:(-sizes[i],float(v[l==i,0].mean())));ll=np.zeros(nc,int);ll[o]=np.arange(1,nc+1);l=ll[l];rows=[];allarr[f'p{mat}']=v;allarr[f'f{mat}']=f
 print('mat',mat,'T',len(f),'compN',nc,'bbox',np.round(v.min(0)*1000,1),np.round(v.max(0)*1000,1))
 for i in range(1,nc+1):
  ff=f[l[f[:,0]]==i];uu,iv=np.unique(ff,return_inverse=True);p=v[uu];ff=iv.reshape(-1,3);arr={'id':i,'triangles':len(ff),'vertices':len(p),'min_mm':(p.min(0)*1000).tolist(),'max_mm':(p.max(0)*1000).tolist(),'center_mm':(p.mean(0)*1000).tolist()};rows.append(arr)
  if p.max(0)[1]>1.4 and p.min(0)[1]>1.25:
   allarr[f'p{mat}_{i}']=p;allarr[f'f{mat}_{i}']=ff
   if mat!=1:print(' ',i,len(ff),np.round(p.min(0)*1000,1),np.round(p.max(0)*1000,1))
 result[mat]=rows
np.savez_compressed('private-akane-native.npz',**allarr);Path('private-akane-census.json').write_text(json.dumps(result,indent=2))
