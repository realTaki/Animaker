import sys,json,struct,collections,hashlib,time
from pathlib import Path
import numpy as np
R=Path(sys.argv[1]);sys.path.insert(0,str(R/'base/qa'));import strict_crossing_gate as gate
p=Path(sys.argv[2]);raw=p.read_bytes();l=struct.unpack_from('<I',raw,12)[0];g=json.loads(raw[20:20+l]);buf=raw[28+l:]
def get(i):
 a=g['accessors'][i];v=g['bufferViews'][a['bufferView']];dt={5123:'<u2',5125:'<u4',5126:'<f4'}[a['componentType']];n={'SCALAR':1,'VEC3':3}[a['type']];return np.frombuffer(buf,dtype=dt,count=a['count']*n,offset=v.get('byteOffset',0)+a.get('byteOffset',0)).reshape(-1,n)
r=json.load(open(sys.argv[3]));assert r['glbSHA']==hashlib.sha256(raw).hexdigest()
def one(pose):
 start=time.monotonic();M=[]
 for i,(m,a) in enumerate(zip(g['meshes'],pose['meshPositions'])):
  x=m['primitives'][0];F=get(x['indices']).reshape(-1,3).astype(int);P=np.asarray(a['P'],float).reshape(-1,3);assert len(P)==g['accessors'][x['attributes']['POSITION']]['count'];M.append((m['name'],m['extras']['semantic_part'],P,F))
 cross=[];selfr=[]
 for i,(a,pa,P,F) in enumerate(M):
  if pa in ('head','hair','eyes','body','hand','oral'):
   q=gate.exact(P,F,np.ones(len(F),bool))
   if len(q):selfr.append({'name':a,'part':pa,'count':len(q)})
  for j in range(i):
   b,pb,Q,G=M[j];parts={pa,pb}
   if not(parts in ({'hair','head'},{'hair','eyes'},{'hair'},{'head','eyes'},{'head','oral'},{'hair','garment'},{'hand','garment'},{'body','garment'})):continue
   # Body-apparel is not a physical fit gate because skin carrier and clothing can be overlap layers.
   if parts=={'body','garment'}:continue
   if np.any(P.min(0)>Q.max(0))or np.any(Q.min(0)>P.max(0)):continue
   q=gate.cross_exact(P,F,Q,G)
   if len(q):cross.append({'A':a,'B':b,'parts':sorted(parts),'count':len(q)})
 counts=collections.Counter()
 for q in cross:counts['/'.join(q['parts'])]+=q['count']
 print(pose['clip'],pose['t'],dict(counts),selfr[:10],time.monotonic()-start,flush=True)
 return {'clip':pose['clip'],'t':pose['t'],'crossCount':dict(counts),'self':selfr,'cross':cross,'seconds':time.monotonic()-start}
a=[]
for x in r['posedArrays']:a.append(one(x))
Path(sys.argv[4]).write_text(json.dumps({'sourceSha':r['glbSHA'],'scope':'four actual GLTFLoader sampled posed states; same rest strict selected pair families, no continuous collision guarantee','poses':a},indent=2))
