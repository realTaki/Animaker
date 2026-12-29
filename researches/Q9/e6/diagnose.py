"""Post-seal exact physical failure localization, no fit or threshold changes."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
sys.path.insert(0,str(Path(sys.argv[1])/'base/qa'))
from posed_glb import PosedGLB
from strict_crossing_gate import exact
a=np.load(D/'private/fit-input.npz');F=a['garment_F'];m={k:PosedGLB(D/'private'/f'{k}.glb')for k in ('source','A','B')}
f={}
for k in m:
 z=np.load(D/'private'/f'{k}-raw-map.npz')['garment_raw'];_,f[k]=np.unique(z,return_index=True)
r=json.load(open(D/'result.json'));out=[]
for row in r['states']:
 if not any(row[k]['new_self_pairs'] or (row['held'] and row[k]['min_facet_area_ratio']<.25)for k in ('A','B')):continue
 x=dict(zip(['Chest_L','Spine_L'],row['weights']));clip={'rest':None,'bend':'Bend','side':'Side'}[row['pose']]
 def pts(k):return next(z.points for z in m[k].parts(morphs=x,clip=clip,time=1 if clip else 0)if z.name=='garment/0')[f[k]]
 p=pts('source');sr=exact(p,F,np.ones(len(F),bool));pn=np.cross(p[F[:,1]]-p[F[:,0]],p[F[:,2]]-p[F[:,0]]);sa=np.linalg.norm(pn,axis=1)
 rec={'shape':row['shape'],'pose':row['pose'],'source_self_total':len(sr)}
 for k in ('A','B'):
  if not(row[k]['new_self_pairs']or(row['held']and row[k]['min_facet_area_ratio']<.25)):continue
  q=pts(k);c=exact(q,F,np.ones(len(F),bool));new=sorted(set(map(tuple,c))-set(map(tuple,sr)));nn=np.cross(q[F[:,1]]-q[F[:,0]],q[F[:,2]]-q[F[:,0]]);qa=np.linalg.norm(nn,axis=1);ix=np.flatnonzero(sa>=1e-12);j=int(ix[np.argmin(qa[ix]/sa[ix])]);rr={'new_self_pair_IDs':[list(map(int,z))for z in new],'new_self_pair_midpoints_m':[q[F[list(z)]].mean((0,1)).tolist()for z in new],'worst_facet_ID':j,'source_area_mm2':float(sa[j]*5e5),'candidate_area_mm2':float(qa[j]*5e5),'area_ratio':float(qa[j]/sa[j]),'source_face_centroid_m':p[F[j]].mean(0).tolist()}
  rec[k]=rr
 out.append(rec)
(D/'failure-diagnosis.json').write_text(json.dumps({'scope':'Post-seal native GLB actual pair centroid positions, exact same strict gates, not intersection point or new score','rows':out},indent=2)+'\n')
