"""Read-only diagnosis of why the selected wide wrap fails. Calculate
unprojected straight guide chords as analytic intermediate, not fourth mesh."""
from pathlib import Path
import json
import numpy as np
from glb_io import GLB
from prepare import ROLE,gridmap
D=Path(__file__).parent;G=json.loads((D/'guides.json').read_text())
def stats(x):return np.percentile(x,[0,50,95,100]).tolist()
def along(line,t):
 p=np.array(line);d=np.linalg.norm(np.diff(p,axis=0),axis=1);s=np.r_[0,np.cumsum(d)];return np.column_stack([np.interp(t*s[-1],s,p[:,i])for i in range(3)])
def capgap(v,cap):
 a=np.array(cap['a']);d=np.array(cap['b'])-a;q=np.clip((v-a)@d/(d@d),0,1);return np.linalg.norm(v-a-q[:,None]*d,axis=1)-cap['r']
out={}
for role,r in ROLE.items():
 h=GLB(r['file']);m,rim,rh,ix,T=gridmap(h,r);p=h.arr(h.prim(r['node'])['attributes']['POSITION']).astype(float);nu,nv=r['nu'],r['nv'];original=p[m].reshape(2,nv+1,nu+1,3)[1,::-1];g=G[role]
 u=np.linspace(0,1,nu+1);v=np.linspace(0,1,nv+1);L=along(g['innerBorderLeft'],v);R=along(g['innerBorderRight'],v)
 chord=L[:,None,:]+(R-L)[:,None,:]*u[None,:,None];orig=original.reshape(-1,3);raw=chord.reshape(-1,3)
 # Same ordinal original grid vs resampled equal arc fraction, a diagnostic
 # not claiming exact original arc alignment; evaluate midline lateral loss.
 mid=nu//2;inward=(original[:,mid,0]-chord[:,mid,0])*g['outward'][0]
 r0={'originalMinusStraightMidlineLateralMm':stats(inward*1000),'originalMinusStraightWholeXYZMm':stats(np.linalg.norm(orig-raw,axis=1)*1000),'originalMidStations':[{'fraction':float(v[k]),'original':original[k,mid].tolist(),'chord':chord[k,mid].tolist()}for k in [0,nv//4,nv//2,3*nv//4,nv]],'arms':{}}
 for arm in ['B','C']:
  native=json.loads((D/f'{role}-{arm}-edge-native.json').read_text());after=np.array(native['vertices'][:native['innerCount']]);q=chord+np.asarray(g['outward'])[None,None]*(np.sin(np.pi*u)[None,:,None]*((.015 if arm=='C' else 0.)*v[:,None,None]*np.sin(2*np.pi*3*u)[None,:,None]));q=q.reshape(-1,3)
  g0=np.min([capgap(q,c)for c in g['avoid']],axis=0);g1=np.min([capgap(after,c)for c in g['avoid']],axis=0);shift=np.linalg.norm(after-q,axis=1)
  r0['arms'][arm]={'preProjectionSignedCapsuleGapMm':stats(g0*1000),'postProjectionSignedCapsuleGapMm':stats(g1*1000),'preViolationsBelow6mm':int((g0<.006).sum()),'postViolationsBelow6mm':int((g1<.006-1e-8).sum()),'capsuleProjectionShiftMm':stats(shift*1000),'movedVerticesOver1mm':int((shift>.001).sum()),'pointCount':len(q)}
 out[role]=r0
 print(role,'chord collapse lateral mm',r0['originalMinusStraightMidlineLateralMm'],'B capsule',r0['arms']['B'],flush=True)
(D/'mechanism-receipt.json').write_text(json.dumps(out,indent=2)+'\n')
