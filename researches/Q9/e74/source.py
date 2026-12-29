from collections import Counter,OrderedDict,defaultdict
from pathlib import Path
import json,sys,hashlib,struct,importlib.util
import numpy as np
D=Path(__file__).resolve().parent;R=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}')
sys.path.insert(0,str(R/'base/qa'));from native_skin_palette import NativeGLB,refs,require
from posed_glb import PosedGLB
H=lambda b:hashlib.sha256(b).hexdigest();S=lambda p:H(Path(p).read_bytes())
def J(p):return json.loads(Path(p).read_text())
def dump(p,v):
 with Path(p).open('x')as f:json.dump(v,f,allow_nan=False,indent=2);f.write('\n')
ROLE={'Pilot':(R/'dist/pilot/anime-pilot.glb','debe36af559354a29572f48dccbe0bfddf70018e7152dc8594b22494dd884ede',34,311272,179170),'Willow':(R/'dist/willow/willow-wardrobe.glb','3a81d9959714a92691ab2fdb69aae35304d35587ec9a7019f0e108cb8414d751',215,326632,183038)}
CONTROL={'PC':(Path('${ANIMAKE_SIROINO_ORIGINAL_BUDGET_STUDY}/PC-original-copy.glb'),'00bef6f5b2e095a557ebab89c50f56a558ca7c3236210f55f67135c081292029',1,16704,9807),'Mobile':(Path('${ANIMAKE_SIROINO_ORIGINAL_BUDGET_STUDY}/Mobile-original-copy.glb'),'ce64af4973f646e6acf4e0f6ec6d52d2977208df048ea4b6b07c84b5d5748a71',1,3500,2317)}
SOURCE=ROLE|CONTROL;ORIG=Path('${ANIMAKE_Q9_E61_ORIGINAL_STUDY}/source.py')
def unpack(b):
 assert struct.unpack_from('<4sII',b)==(b'glTF',2,len(b))
 n,k=struct.unpack_from('<II',b,12);assert n%4==0 and k==0x4e4f534a
 d=json.loads(b[20:20+n]);m,k=struct.unpack_from('<II',b,20+n);assert m%4==0 and k==0x004e4942 and 28+n+m==len(b)
 return d,b[28+n:],28+n
def misses(x,k,policy='LRU'):
 assert k>0 and policy in ('LRU','FIFO')
 c=OrderedDict();m=0
 for z in x.tolist():
  if z in c:
   if policy=='LRU':c.move_to_end(z)
  else:
   m+=1;c[z]=None
   if len(c)>k:c.popitem(last=False)
 return m
METRICS={'LRU8':(8,'LRU'),'LRU16':(16,'LRU'),'LRU32':(32,'LRU'),'FIFO16':(16,'FIFO')}
def cache_stats(I):return {m:misses(I.ravel(),*x)for m,x in METRICS.items()}
def analyze(role,b,require_source=True):
 if require_source:assert H(b)==SOURCE[role][1]
 d,bb,bstart=unpack(b);A=d['accessors'];V=d['bufferViews'];ac=Counter();vi=Counter()
 if role in ROLE:
  # Full existing source-specific known-reference schema guard.
  g=NativeGLB(b);assert g.doc==d and g.buf==bb
  for obj,k in refs(d):ac[obj[k]]+=1
  for a in A:vi[a['bufferView']]+=1
  for im in d.get('images',[]):vi[im['bufferView']]+=1
 else:
  # Immutable e61 qualified source-specific sparse morph + texture layout,
  # retaining every nonselected source byte, no new shape/target access.
  spec=importlib.util.spec_from_file_location('source61',ORIG);s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s);s.inspect_layout(d,bb)
  for m in d['meshes']:
   for p in m['primitives']:
    ac.update(p['attributes'].values());ac[p['indices']]+=1
    for t in p.get('targets',[]):ac.update(t.values())
  for skin in d['skins']:ac[skin['inverseBindMatrices']]+=1
  for anim in d['animations']:
   for s in anim['samplers']:ac.update([s['input'],s['output']])
  def walk(x,key=''):
   if isinstance(x,dict):
    for k,v in x.items():yield from walk(v,k)
   elif isinstance(x,list):
    for v in x:yield from walk(v,key)
   elif key=='bufferView':yield x
  vi.update(walk(d))
 # All raw views nonoverlapping, no dependent payload aliases.
 assert len(d['buffers'])==1 and d['buffers'][0]['byteLength']<=len(bb)<=d['buffers'][0]['byteLength']+3
 cursor=0
 for x in sorted(V,key=lambda v:v.get('byteOffset',0)):
  o=x.get('byteOffset',0);n=x['byteLength'];assert o>=cursor and o+n<=len(bb)and x.get('buffer')==0
  cursor=o+n
 owners=defaultdict(list)
 for i,n in enumerate(d['nodes']):
  if 'mesh'in n:owners[n['mesh']].append(i)
 rows=[];raw={}
 for mi,m in enumerate(d['meshes']):
  assert len(m['primitives'])==1 and len(owners[mi])==1
  for pi,p in enumerate(m['primitives']):
   assert p.get('mode',4)==4 and 'indices'in p and 'extensions'not in p
   # Explicit source primitive metadata only prior known vertex/rim semantics.
   mat=d['materials'][p['material']] if 'material'in p else {}
   assert mat.get('alphaMode','OPAQUE')=='OPAQUE'
   a0=p['indices'];a=A[a0];v0=a['bufferView'];v=V[v0];dt=np.dtype({5121:'u1',5123:'<u2',5125:'<u4'}[a['componentType']]);n=a['count']
   assert ac[a0]==vi[v0]==1 and a['type']=='SCALAR' and not a.get('normalized',False) and 'sparse'not in a and 'extensions'not in a and 'extensions'not in v
   assert v.get('target',34963)==34963 and a.get('byteOffset',0)==0 and v.get('byteStride',dt.itemsize)==dt.itemsize and v['byteLength']==n*dt.itemsize and n%3==0
   o=v.get('byteOffset',0);x=np.frombuffer(bb,dtype=dt,offset=o,count=n).reshape(-1,3)
   pc=A[p['attributes']['POSITION']]['count'];lo=int(x.min());hi=int(x.max());assert 0<=lo<=hi<min(pc,np.iinfo(dt).max)
   assert a.get('min',[lo])==[lo] and a.get('max',[hi])==[hi]
   U,count=np.unique(x,return_counts=True)
   raw[a0]=x;rows.append({'meshID':mi,'primitiveID':pi,'nodeID':owners[mi][0],'nodeName':d['nodes'][owners[mi][0]].get('name',''),'accessorID':a0,'bufferViewID':v0,'originalComponentType':a['componentType'],'candidateByteOffsetAbsolute':bstart+o,'actualDeclaredVertices':pc,'actualTriangles':len(x),'actualUsedVertices':len(U),'actualMaximumCornerUseCount':int(count.max()),'actualRawIndexSHA256':H(x.tobytes()),'actualMaterialOpaque':True,'actualOriginalCacheMisses':cache_stats(x)})
 assert len(rows)==len(raw)==SOURCE[role][2] and sum(v['actualTriangles']for v in rows)==SOURCE[role][3] and sum(v['actualDeclaredVertices']for v in rows)==SOURCE[role][4]
 return d,rows,raw
