from pathlib import Path
import os
import sys,json,hashlib
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
R=Path(os.environ['ANIMAKE_REPO']).resolve();sys.path.insert(0,str(R/'base/qa'))
from posed_glb import PosedGLB
from render_views import Camera,raster
p=Path(os.environ['ANIMAKE_CARLOTTA_VRM']).resolve();assert hashlib.sha256(p.read_bytes()).hexdigest()=='cfe44a45f37cbd96566819e8d950da501fbcaf60145893d743b4bc34964acf76';m=PosedGLB(p);parts={a.name:a for a in m.parts()};meta=m.doc['extensions']['VRM']['meta'];print('META', {k:meta.get(k)for k in ['title','author','licenseName','commercialUssageName','otherLicenseUrl']})
def weld(P,F):
 u=np.unique(F);p,iv=np.unique(P[u],axis=0,return_inverse=True);f=iv[np.searchsorted(u,F)];return p,f
def comps(p,f):
 ed=np.vstack((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]));n,l=connected_components(coo_matrix((np.ones(len(ed)),tuple(ed.T)),shape=(len(p),len(p))).tocsr(),directed=False);sz=np.bincount(l[f[:,0]]);o=sorted(range(n),key=lambda i:(-sz[i],float(p[l==i,0].mean())));lnew=np.zeros(n,int);lnew[o]=np.arange(1,n+1);return lnew[l],n
G={};arr={};ids={}
for node,j,name,d in m.surfaces():
 mat=d['material'];pt=parts[name];P,F=weld(pt.points,pt.triangles);G[mat]=(P,F);print('part',mat,name,m.doc['materials'][mat]['name'],len(F),np.round(P.min(0)*1000,1),np.round(P.max(0)*1000,1))
 if mat in [19,20,25,28]:
  l,n=comps(P,F);print('compN',mat,n)
  for i in range(1,n+1):
   if mat==20 and i>15:break
   f=F[l[F[:,0]]==i];u,iv=np.unique(f,return_inverse=True);v=P[u];f=iv.reshape(-1,3);ids[f'{mat}-{i}']={'T':len(f),'V':len(v),'min_mm':(v.min(0)*1000).tolist(),'max_mm':(v.max(0)*1000).tolist(),'center_mm':(v.mean(0)*1000).tolist()}
   if mat in[19,28]:print(i,len(f),len(v),np.round(v.min(0)*1000,1),np.round(v.max(0)*1000,1))
   arr[f'p{mat}_{i}']=v;arr[f'f{mat}_{i}']=f
for k,(p,f)in G.items():arr[f'p{k}']=p;arr[f'f{k}']=f
np.savez_compressed('private-native.npz',**arr);Path('private-source-census.json').write_text(json.dumps({'source_sha256':'cfe44a45f37cbd96566819e8d950da501fbcaf60145893d743b4bc34964acf76','meta':{k:meta.get(k)for k in ['title','author','licenseName','commercialUssageName','otherLicenseUrl']},'parts':ids},indent=2))
