"""Reporting-only true source point-to-candidate triangle surface distance; no selection/gate."""
from pathlib import Path
import sys,json,time
import numpy as np
D=Path(__file__).resolve().parent;O=Path('${ANIMAKE_Q9_E3_ORIGINAL_STUDY}')
sys.path.insert(0,str(O))
from source_native import skin_matrices,deform,POSES
z=np.load(O/'private/native-evaluator-source.npz')
g={k:z['C_armcover_'+k]for k in ['P','F','J','W','UV','N','ids','source_tri_ids']}
rig=(z['bones'],z['bind'],z['parent'])
grid=np.load(D/'private-akane-distal-grid.npz')['native_local_grid']
roster=[('held_Bend60_.47','Bend60',.47),('held_Bend90_.68','Bend90',.68),('held_RaiseFlex_.82','RaiseFlex',.82)]
def nearest_points(P,T):
    # Orthogonal triangle-plane projection if barycentric inside, otherwise minimum point-segment distance.
    p=P[:,None,:];a,b,c=(T[None,:,i,:]for i in range(3));u=b-a;v=c-a;w=p-a
    uu=np.sum(u*u,axis=-1);uv=np.sum(u*v,axis=-1);vv=np.sum(v*v,axis=-1)
    wu=np.sum(w*u,axis=-1);wv=np.sum(w*v,axis=-1);den=uu*vv-uv*uv
    valid=den>1e-30; s=(wu*vv-wv*uv)/np.where(valid,den,1.);t=(wv*uu-wu*uv)/np.where(valid,den,1.)
    distance=np.where(valid&(s>=0)&(t>=0)&(s+t<=1),np.sum((w-s[...,None]*u-t[...,None]*v)**2,axis=-1),np.inf)
    for x,y in [(a,b),(b,c),(c,a)]:
        e=y-x;r=p-x;tt=np.clip(np.sum(r*e,axis=-1)/np.maximum(np.sum(e*e,axis=-1),1e-30),0,1)
        distance=np.minimum(distance,np.sum((r-tt[...,None]*e)**2,axis=-1))
    return np.sqrt(distance.min(axis=1))
# Elementary numerical identities are code unit checks only, not source results.
assert np.allclose(nearest_points(np.array([[.25,.25,2.],[1.,1.,0.],[0.,0.,0.]]),np.array([[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]]])),[2.,np.sqrt(.5),0.])
rows=[];start=time.monotonic()
for label,clip,t in roster:
    M=skin_matrices(rig,{k:(axis,deg*t)for k,(axis,deg)in POSES[clip].items()});p=deform(g,M);sq=p[grid].reshape(-1,3);assert len(sq)==288
    r={'label':label,'clip':clip,'time_s':t,'actual_original_points':len(sq),'arms':{}}
    for a in 'AB':
        q=np.load(D/f'private-{a}-map.npz');f=q['full_physical_F'][-256:]
        d=nearest_points(sq,p[f])*1000
        r['arms'][a]={'RMS_mm':float(np.sqrt(np.mean(d*d))),'p95_mm':float(np.quantile(d,.95)),'max_mm':float(d.max()),'retained_original_rim_nearest_max_mm':float(max(d[:32].max(),d[-32:].max()))}
    rows.append(r)
out={'scope':'original 288 known true native source grid points to nearest of all 256 actual coarse patch triangles, one-direction Euclidean distance; fixed new held diagnostic times; supplemental, no replacement for primary material-row corresponding error, no bidirectional/surface integral guarantee','rows':rows,'elapsed_s':time.monotonic()-start}
(D/'surface-report.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
