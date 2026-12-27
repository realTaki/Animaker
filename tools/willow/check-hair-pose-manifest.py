"""Small deterministic guard test: reports may coexist with true pose dumps,
but a changed pose or wrong source asset must be rejected."""
from pathlib import Path
import json,tempfile
from hair_pose_manifest import manifest,read_pose,digest,expected
def rejects(fn):
 try:fn()
 except (ValueError,FileNotFoundError):return
 raise AssertionError('Unverified pose evidence was accepted')
with tempfile.TemporaryDirectory()as d:
 root=Path(d);asset=root/'actual.glb';asset.write_bytes(b'fixture actual geometry');bad=root/'old.glb';bad.write_bytes(b'prior same-sized geometry')
 records=[]
 for name,(pose,t)in expected(True).items():
  raw=json.dumps({'pose':pose,'t':t,'meshes':[{'kind':'head'}]}).encode()
  (root/name).write_bytes(raw);records.append({'file':name,'pose':pose,'time':t,'sha256':digest(raw)})
 meta={'version':1,'dense':True,'assetSHA256':digest(asset.read_bytes()),'poses':records}
 fp=root/'pose-manifest.json';fp.write_text(json.dumps(meta))
 (root/'layers-standing.json').write_text(json.dumps({'summary':{'total':9}}))
 m,r=manifest(root,asset);assert len(r)==10 and 'layers-standing.json'not in r
 assert read_pose(root/'standing.json',m,r)['pose']=='standing'
 rejects(lambda:manifest(root,bad));rejects(lambda:read_pose(root/'layers-standing.json',m,r))
 p=root/'standing.json';p.write_bytes(p.read_bytes()+b' ');rejects(lambda:read_pose(p,m,r))
 wrong=dict(meta,poses=records[:-1]);fp.write_text(json.dumps(wrong));rejects(lambda:manifest(root,asset))
 wrong=dict(meta,poses=[*records[:-1],records[0]]);fp.write_text(json.dumps(wrong));rejects(lambda:manifest(root,asset))
print('Manifest fixtures: exact 10 poses, unrelated report ignored, wrong GLB/modified pose/extra report/incomplete/duplicate rejected.')
