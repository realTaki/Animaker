"""Pair the same shared strict gate across actual posed component meshes.
Root/scalp overlap and inter-layer attachment count are NOT blanket passes.
A chosen head face band is reported in addition to the raw all-head totals.
"""
from pathlib import Path
import sys,json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'base/qa'))
# This gate is the only triangle crossing implementation.
import strict_crossing_gate as gate
from hair_pose_manifest import manifest,read_pose
if '--check' in sys.argv and '--asset' not in sys.argv:raise SystemExit('Formal pose check requires --asset CURRENT.glb')
root=Path(sys.argv[1]);out={};m,records=manifest(root,sys.argv[sys.argv.index('--asset')+1]if '--asset'in sys.argv else None)
for name in sorted(records):
 path=root/name;data=read_pose(path,m,records);pose=data['pose'];groups=data['meshes'];targets=[m for m in groups if m['kind'] in ('head','apparel')];locks=[m for m in groups if m['kind']=='hair']
 # Head and hair are on the same joint at rest; other poses address actual
 # raised sleeves and bodice/shoulder contact. Record all raw pairs (no exemption).
 # Hair now has actual deforming bones: every pose must check head too.
 # For the historic rigid-head R8 and R9 comparison argument, use --rigid-head.
 if pose!='standing' and '--rigid-head' in sys.argv:targets=[m for m in targets if m['kind']=='apparel']
 # Exact gate on each physical overlapping primitive pair. Mesh-local AABB
 # filtering is conservative: any actual triangle crossing must have both
 # triangles inside the overlapping component bounding boxes. Retain explicit
 # raw pair count and the same exact narrow-phase gate; no new intersection test.
 def packed(m):
  v=np.asarray(m['positions'],float).reshape(-1,3);f=np.asarray(m['indices'],int).reshape(-1,3);tri=v[f]
  return v,f,tri.min(1),tri.max(1),tri.min((0,1)),tri.max((0,1))
 L=[(m,packed(m)) for m in locks];T=[(m,packed(m)) for m in targets]
 totals={};headVisible={};headOther={}
 for other,(v,f,lo,hi,minimum,maximum) in T:
  mask=None
  if other['kind']=='head':
   rr=np.asarray(other['rest']).reshape(-1,3);c=rr[f].mean(1)
   mask=(c[:,2]>.075)&(np.abs(c[:,0])<.115)&(c[:,1]>1.48)&(c[:,1]<1.650)
  for lock,(lv,lf,llo,lhi,lminimum,lmaximum) in L:
   low=np.maximum(minimum,lminimum);high=np.minimum(maximum,lmaximum)
   if np.any(low>high):continue
   i=np.flatnonzero(((hi>=low)&(lo<=high)).all(1));j=np.flatnonzero(((lhi>=low)&(llo<=high)).all(1))
   if not len(i) or not len(j):continue
   V=np.concatenate([v,lv]);F=np.concatenate([f[i],lf[j]+len(v)])
   select=np.arange(len(F))<len(i);chosen=select if len(i)<len(j) else ~select
   bad=gate.exact(V,F,chosen);cross=bad[(bad[:,0]<len(i))&(bad[:,1]>=len(i))]
   if not len(cross):continue
   key=other['name']+' | '+lock['name'];totals[key]=len(cross)
   if mask is not None:
    n=int(mask[i[cross[:,0]]].sum());group=lock['name']
    if n:headVisible[group]=headVisible.get(group,0)+n
    if len(cross)-n:headOther[group]=headOther.get(group,0)+len(cross)-n
 key=pose if data['t'] in (0,1.2) else pose+' @ '+str(data['t'])
 out[key]={'time':data['t'],'crossPartPairs':int(sum(totals.values())),'headVisibleBandPairs':headVisible,'headOtherPairs':headOther,'byPart':totals}
 print(pose,'raw cross-part',sum(totals.values()),'visible face',sum(headVisible.values()),'head elsewhere',sum(headOther.values()),flush=True)
(root/'summary.json').write_text(json.dumps({'scope':'Real posed GLB. Exact nonadjacent strict crossings across hair/target primitives. No exempt contacts, no pose clearance proof, no coplanar contact proof. Region separates visible-front face from other head triangles and is reported in addition to raw totals.','assetSHA256':m['assetSHA256'],'poses':out},indent=2)+'\n')

if '--check' in sys.argv:
 if len(out)!=10:raise SystemExit('Expected all ten actual pose samples')
 if any(sum(v['headVisibleBandPairs'].values()) or v['crossPartPairs']!=sum(v['headOtherPairs'].values()) for v in out.values()):raise SystemExit('Exposed face or apparel strict crossing remains; inspect report')
