import sys,struct,json,hashlib,collections,math,time
from pathlib import Path
import numpy as np
R=Path(sys.argv[1]);D=Path(__file__).parent;src=Path(sys.argv[2]);out=sys.argv[3]
sys.path.insert(0,str(R/'base/qa'));import strict_crossing_gate as gate
raw=src.read_bytes();_,_,l=struct.unpack_from('<4sII',raw);assert l==len(raw);jlen=struct.unpack_from('<I',raw,12)[0];g=json.loads(raw[20:20+jlen]);b=memoryview(raw)[28+jlen:];assert len(b)==g['buffers'][0]['byteLength']
def get(i):
 a=g['accessors'][i];v=g['bufferViews'][a['bufferView']];dt={5121:'u1',5123:'<u2',5125:'<u4',5126:'<f4'}[a['componentType']];n={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}[a['type']];return np.frombuffer(b,dtype=dt,count=a['count']*n,offset=v.get('byteOffset',0)+a.get('byteOffset',0)).reshape(-1,n).copy()
M=[];heads=[];T=0;V=0
for m in g['meshes']:
 p=m['primitives'][0];a=p['attributes'];P=get(a['POSITION']);F=get(p['indices']).reshape(-1,3).astype(int);N=get(a['NORMAL']);J=get(a['JOINTS_0']);W=get(a['WEIGHTS_0']);U=get(a['TEXCOORD_0'])
 assert all(np.isfinite(q).all()for q in (P,N,W,U)) and F.min()>=0 and F.max()<len(P) and J.max()<len(g['skins'][0]['joints'])
 wp,iv=np.unique(P,axis=0,return_inverse=True);iv=iv.reshape(-1);wf=iv[F];d=collections.defaultdict(list)
 for q in wf:
  for x,y in zip(q,np.roll(q,-1)):d[tuple(sorted((int(x),int(y))))].append((int(x),int(y)))
 boundary=[k for k,v in d.items()if len(v)==1];nonman=sum(len(v)>2 for v in d.values());dirbad=sum(len(v)==2 and v[0]==v[1]for v in d.values())
 deg=np.linalg.norm(np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]),axis=1);rec={'name':m['name'],'part':m['extras']['semantic_part'],'V':len(P),'T':len(F),'weldedV':len(wp),'boundaryEdges':len(boundary),'nonmanifold':nonman,'orientationBad':dirbad,'degenerate':int((deg<=1e-11).sum()),'weightsMaxError':float(np.max(abs(W.sum(1)-1))),'zeroNormals':int((np.linalg.norm(N,axis=1)<.9).sum()),'expectedClosed':m['extras']['expected_closed']}
 if rec['part'] in ('hair','head','eyes','oral','hand','body'):
  # Strict internal pairs; original shared-index physical weld.
  x=gate.exact(wp,wf,np.ones(len(wf),bool));rec['strictSelf']=len(x);rec['firstSelf']=x[:3].tolist()
 else:rec['strictSelf']=None
 M.append((rec,P.astype(float),F));T+=len(F);V+=len(P)
 print(rec['name'],rec['T'],rec['boundaryEdges'],rec['nonmanifold'],rec['orientationBad'],rec['strictSelf'],flush=True)
q=[];T0=time.monotonic()
for i,(a,P,F) in enumerate(M):
 for k in range(i):
  c,Q,G=M[k];parts={a['part'],c['part']}
  if not(parts in ({'hair','head'},{'hair','eyes'},{'hair'},{'head','eyes'},{'head','oral'},{'hair','garment'},{'hand','garment'})):continue
  if np.any(P.min(0)>Q.max(0))or np.any(Q.min(0)>P.max(0)):continue
  ka=gate.cross_exact(P,F,Q,G)
  if len(ka):q.append({'A':a['name'],'B':c['name'],'parts':sorted(parts),'strictPairs':len(ka),'first':ka[:3].tolist()})
print('cross time',time.monotonic()-T0,flush=True)
z={'sha256':hashlib.sha256(raw).hexdigest(),'V':V,'triangles':T,'parts':[a for a,_,_ in M],'strictCrossScope':'actual selected interprimitive parts rest; excludes contacts in rest of costume, coplanar tangency, and sampled animation','strictCross':q,'rig':{'joints':len(g['skins'][0]['joints']),'animations':[a['name']for a in g['animations']]}}
Path(out).write_text(json.dumps(z,indent=2));print('SCOPE COMPLETE',T,collections.Counter({str(k):sum(v['strictPairs'] for v in q if tuple(v['parts'])==k) for k in set(tuple(v['parts'])for v in q)}))
