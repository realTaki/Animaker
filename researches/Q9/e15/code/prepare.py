from pathlib import Path
import os
import sys,json,hashlib
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(os.environ['ANIMAKE_HEAD_OPT_HELPERS']).resolve(strict=True)));sys.path.insert(0,str(Path(os.environ['ANIMAKE_REPO']).resolve(strict=True)/'base/qa'))
from opt_head import load,components
from render_views import Camera,raster
D=Path(__file__).parent;g=load('Sick')['g'];P,T=g['P'],g['T'];cs=components(P,g['F']);f=np.repeat(np.arange(len(g['F'])),[len(x)-2 for x in g['F']]);e=np.isin(f,cs[7]['rawFaceIndices']);idx=np.unique(T[e]);V=P[idx];F=np.searchsorted(idx,T[e]);q=np.load(D/'private-source-patch-roster.npz');ix=q['triangleIDs'];ring=q['boundary'];assert len(ix)==370 and len(ring)==96
ctr=np.array([.0684,1.149,.026]);SPAN=.048
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
cam=lambda y:Camera(ctr,SPAN,y,0,(360,360))
uv=cam(90)(V[ring])[:,:2]
np.savez(D/'interface.npz',boundaryXYZ=V[ring],boundaryUV=uv)
# Actual source patch isolated source observations only. Never write true source interior xyz in fit folder.
F0=F[ix];t=V[F0];N=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);N/=np.maximum(np.linalg.norm(N,axis=1,keepdims=True),1e-30)
rows=[]
for y in [60,90,120]:
 c=cam(y);hit,_,_=raster(c(V),F0,c.size,one_sided=False);mask=hit>=0
 f=D/f'train-y{y}-mask.png';Image.fromarray(mask.astype('uint8')*255).save(f);r={'camera':c.describe(),'maskSHA':sha(f),'pixels':int(mask.sum())}
 if y==90:
  n=np.zeros((*mask.shape,3));n[mask]=(N@c.axes.T)[hit[mask]]
  np.savez(D/'train-side-normal-observation.npz',normalCamera=n.astype('f4'),visible=mask)
  rgb=np.full(n.shape,248,np.uint8);rgb[mask]=np.round((n[mask]+1)*127.5).astype(np.uint8);Image.fromarray(rgb).save(D/'train-side-normal-actual.png')
  r['actualNormalMapSHA']=sha(D/'train-side-normal-observation.npz')
 rows.append(r)
(D/'observation-receipt.json').write_text(json.dumps({'sourceFBX':'320ed1613cef3ff2aba3445ece04839eb4ff9d210a00071d13f809d795a2c074','exactActualInterfaceSHA':sha(D/'interface.npz'),'visiblySelectedActualSourceNormalObservation':rows,'scope':'fixed real boundary XYZ only; actual source isolated patch silhouette+geometric normal observation, no metric depth or original interior coordinates to fitters'},indent=2)+'\n')
