"""Strict within-primitive contact gate on posed standard GLTFLoader data.
No exemption, separately from cross-component/clothing contact checks.
"""
from pathlib import Path
import sys,json,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'base/qa'))
from strict_crossing_gate import exact
from concurrent.futures import ThreadPoolExecutor
from hair_pose_manifest import manifest,read_pose
args=sys.argv[2:];assert '--asset' in args,'Physical self-contact check requires --asset CURRENT.glb'
i=args.index('--asset');asset=args[i+1];selection=args[:i]+args[i+2:];root=Path(sys.argv[1]);m,records=manifest(root,asset);selection=selection or ['standing','Cloth-turn-and-rest-0.85','Cloth-turn-and-rest-1.20','Cloth-turn-and-rest-4.80'];report={}
for label in selection:
 p=root/(label+'.json');d=read_pose(p,m,records);locks=[m for m in d['meshes'] if m['kind'] in ('hair','head')];assert len(locks)==21,len(locks)
 def check(m):
  v=np.asarray(m['positions'],float).reshape(-1,3);f=np.asarray(m['indices'],int).reshape(-1,3);bad=exact(v,f,np.ones(len(f),bool));return (m['name'],len(bad))
 with ThreadPoolExecutor(max_workers=3) as pool:counts=dict(pool.map(check,locks))
 report[label]={'strictPairs':sum(counts.values()),'byPart':counts};print(label,sum(counts.values()),{k:v for k,v in counts.items() if v},flush=True)
(root/'posed-self.json').write_text(json.dumps(report,indent=2)+'\n')

if any(v['strictPairs'] for v in report.values()):raise SystemExit('At least one actual posed solid has strict self-crossings')
