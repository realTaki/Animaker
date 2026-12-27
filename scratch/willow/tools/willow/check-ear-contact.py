"""Actual posed ear vs. responsible relocated hair geometry and strokes."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[4]/'base/qa'))
from strict_crossing_gate import cross_exact,exact
from topology_gate import GLB
from hair_pose_manifest import manifest,read_pose
p=Path(sys.argv[1]);g=GLB(p);root=Path(sys.argv[2]);hair=Path(sys.argv[3]);m,r=manifest(root,p);hm,hr=manifest(hair,p)
rows=[]
for k in sorted(r):
 a=read_pose(root/k,m,r);b=read_pose(hair/k,hm,hr);d={q['name']:q for q in a['meshes']};other={q['name']:q for q in b['meshes']}
 n='Front drape lock -1 solid';assert d[n]['positions']==other[n]['positions'] and d[n]['indices']==other[n]['indices']
 parts={}
 for n,s in d.items():
  x=g.sample(n,0);assert x['idx']==s['indices'] and np.array_equal(np.asarray(x['pos']).reshape(-1),s['rest']),n
  parts[n]=(np.asarray(s['positions']).reshape(-1,3),np.asarray(s['indices']).reshape(-1,3))
 ears=[n for n in parts if n.startswith(('Auricle','Inner ear'))];hairs=[n for n in parts if n.startswith('Front drape')]
 c={n+' | '+h:len(cross_exact(*parts[n],*parts[h]))for n in ears for h in hairs}
 rawSelf={n:len(exact(*parts[n],np.ones(len(parts[n][1]),bool)))for n in hairs}
 assert not any(c.values())and not any(rawSelf.values()),(k,c,rawSelf)
 rows.append({'pose':a['pose'],'time':a['t'],'earPartHairCross':c,'physicalDrapeAndInkSelf':rawSelf,'matchesMainActualPoseDrape':True})
 print(k,'ear/drape crosses',sum(c.values()),'drape/ink self',sum(rawSelf.values()),flush=True)
(root/'ear-contact-report.json').write_text(json.dumps({'assetSHA':hashlib.sha256(g.raw).hexdigest(),'rows':rows},indent=2)+'\n')
