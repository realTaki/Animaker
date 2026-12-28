"""Read only the exact completed real-pose dump set, not sibling audit JSON.
Bind each pose byte stream to the exported GLB and known role pose schedule.
"""
import hashlib,json,math,re
from pathlib import Path
def digest(b):return hashlib.sha256(b).hexdigest()
def expected(dense):
 rows=[('standing',0),('greet',0),('offer',0),('Cloth turn and rest',1.2)]
 if dense:rows += [('Cloth turn and rest',t)for t in (.65,.85,1.6,2.1,2.8,4.8)]
 return {pose.replace(' ','-')+(f'-{t:.2f}'if t and dense else '')+'.json':(pose,t)for pose,t in rows}
def manifest(root,asset=None):
 root=Path(root);m=json.loads((root/'pose-manifest.json').read_text())
 if m.get('version')!=1 or type(m.get('dense'))is not bool or not re.fullmatch('[0-9a-f]{64}',m.get('assetSHA256','')):raise ValueError('Invalid pose manifest')
 if asset is not None and digest(Path(asset).read_bytes())!=m['assetSHA256']:raise ValueError('Pose manifest belongs to a different actual GLB')
 records=m.get('poses');wanted=expected(m['dense'])
 if not isinstance(records,list)or len(records)!=len(wanted):raise ValueError('Incomplete real pose manifest')
 result={}
 for r in records:
  name=r.get('file')
  if name not in wanted or name in result or (r.get('pose'),r.get('time'))!=wanted[name]or not re.fullmatch('[0-9a-f]{64}',r.get('sha256','')):raise ValueError('Unexpected or duplicate pose manifest record')
  result[name]=r
 return m,result
def read_pose(path,m,records):
 path=Path(path)
 if path.name not in records:raise ValueError('Not a manifest pose file: '+path.name)
 raw=path.read_bytes();r=records[path.name]
 if digest(raw)!=r['sha256']:raise ValueError('Pose bytes changed: '+path.name)
 d=json.loads(raw)
 if (d.get('pose'),d.get('t'))!=(r['pose'],r['time'])or not isinstance(d.get('meshes'),list)or not d['meshes']:raise ValueError('Malformed pose file: '+path.name)
 return d
