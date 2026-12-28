"""Exact actual exported hair P/I and current head physical contact audit."""
from pathlib import Path
import os
import json,hashlib,struct,numpy as np,sys
sys.path.insert(0,str(Path(os.environ['ANIMAKE_REPO_ROOT'])/'base/qa'))
import strict_crossing_gate as g
D=Path(__file__).resolve().parent.parent/'dist';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
headfile=Path(os.environ['WILLOW_CURRENT_HEAD_GLB'])
headmesh=Path(os.environ['WILLOW_CURRENT_HEAD_MESH'])
head=json.loads(headmesh.read_text());assert sha(headfile)=='00f8b9b026306a58c9213d785501ead85c908a7e5132d33970f71772aac71ed1'
def decode(p):
 raw=p.read_bytes();jlen,jkind=struct.unpack_from('<II',raw,12);assert jkind==0x4e4f534a
 j=json.loads(raw[20:20+jlen]);b0=28+jlen;bkind=struct.unpack_from('<I',raw,b0-4)[0];assert bkind==0x004e4942
 def access(i):
  q=j['accessors'][i];v=j['bufferViews'][q['bufferView']];typ={5126:'<f4',5123:'<u2',5125:'<u4',5121:'u1'}[q['componentType']];ct={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4}[q['type']];o=b0+v.get('byteOffset',0)+q.get('byteOffset',0);arr=np.frombuffer(raw,dtype=typ,count=q['count']*ct,offset=o);return arr.reshape(q['count'],ct)
 out=[]
 for node in j['nodes']:
  if 'mesh' not in node:continue
  assert all(k not in node for k in ('matrix','translation','rotation','scale'))
  m=j['meshes'][node['mesh']];assert len(m['primitives'])==1
  f=m['primitives'][0];out.append({'name':node.get('extras',{}).get('originalName',node['name']),'P':access(f['attributes']['POSITION']).astype(float),'F':access(f['indices']).astype(int).reshape(-1,3)})
 return out
def arrays(m):return np.asarray(m['P'],np.float32).astype(float),np.asarray(m['F'],int)
def cnt(a,b):
 p,f=arrays(a);q,k=arrays(b);a=p[f];b=q[k];lo=np.maximum(a.min((0,1)),b.min((0,1)));hi=np.minimum(a.max((0,1)),b.max((0,1)))
 if (lo>hi).any():return 0
 i=np.where(((a.max(1)>=lo)&(a.min(1)<=hi)).all(1))[0];j=np.where(((b.max(1)>=lo)&(b.min(1)<=hi)).all(1))[0]
 return len(g.cross_exact(p,f[i],q,k[j])) if len(i) and len(j) else 0
rows=[]
for id in ['G30','G40','G42']:
 path=D/f'willow-segmented-{id}-fixed-pigment.glb';actual=decode(path);q=json.loads((D/f'groom-{id}.json').read_text())['meshes'];assert len(q)==len(actual)
 for x,y in zip(q,actual):
  p,f=arrays(x);assert x['name']==y['name'] and np.array_equal(p,y['P'])and np.array_equal(f,y['F'])
 selfs=[];cross=[];heads=[];top=[]
 for i,x in enumerate(actual):
  p,f=arrays(x);n=len(g.exact(p,f,np.ones(len(f),bool)))
  edge,c=np.unique(np.sort(np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[0,2]]]),1),axis=0,return_counts=True)
  deg=int((np.linalg.norm(np.cross(p[f[:,1]]-p[f[:,0]],p[f[:,2]]-p[f[:,0]]),axis=1)<1e-12).sum())
  top.append({'name':x['name'],'V':len(p),'T':len(f),'boundary':int((c==1).sum()),'nonmanifold':int((c>2).sum()),'degenerate':deg})
  if n:selfs.append([x['name'],n])
  for y in actual[:i]:
   n=cnt(x,y)
   if n:cross.append([x['name'],y['name'],n])
  for y in head:
   n=cnt(x,y)
   if n:heads.append([x['name'],y['name'],n])
 rec={'id':id,'actual_glb_sha256':sha(path),'actual_position_indices_match_float32_authoring':True,'self_sum':sum(s[1]for s in selfs),'interclump_sum':sum(s[2]for s in cross),'head_sum':sum(s[2]for s in heads),'self_pairs_by_part':selfs,'interclump_pairs':cross,'head_pairs':heads,'topology':top}
 print(id,rec['self_sum'],rec['interclump_sum'],rec['head_sum'],sum(z['T'] for z in top),len(top),flush=True);rows.append(rec)
(D/'G30-G40-G42-actual-export-contact.json').write_text(json.dumps({'head_glb_sha256':sha(headfile),'head_mesh_sha256':sha(headmesh),'note':'Actual binary accessors decoded from ordinary fixed-pigment GLB; exact authoring Float32/index. Physical current head exact Float32 array. No game mesh import.','arms':rows},indent=2)+'\n')
