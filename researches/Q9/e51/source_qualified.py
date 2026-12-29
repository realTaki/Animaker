"""Qualified exact authorized native sources; existing source schema guard from Q9/e33."""
from pathlib import Path
import sys,hashlib,json,time
from collections import Counter,defaultdict
import numpy as np
D=Path(__file__).parent;R=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}')
sys.path.insert(0,str(R/'base/qa'))
from native_skin_palette import NativeGLB,refs
from posed_glb import PosedGLB
S=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
sha=lambda b:hashlib.sha256(b).hexdigest()
SOURCE={'Pilot':{'path':R/'dist/pilot/anime-pilot.glb','sha':'debe36af559354a29572f48dccbe0bfddf70018e7152dc8594b22494dd884ede'},'Willow':{'path':R/'dist/willow/willow-wardrobe.glb','sha':'3a81d9959714a92691ab2fdb69aae35304d35587ec9a7019f0e108cb8414d751'}}
def require(ok,s):
 if not ok:raise ValueError(s)
def analyze(data):
 """Verify actual standard schema + exact source index-only dedicated replannable range."""
 g=NativeGLB(data);d=g.doc;A=d['accessors'];V=d['bufferViews'];role_by_accessor=defaultdict(list);vr=defaultdict(list)
 for obj,k in refs(d):
  role_by_accessor[obj[k]].append(k)
 for i,a in enumerate(A):vr[a['bufferView']].append(('accessor',i))
 for i,im in enumerate(d.get('images',[])):vr[im['bufferView']].append(('image',i))
 require(set(vr)==set(range(len(V))),'Orphan or unknown bufferView reference')
 # Source unreferenced original accessors permitted only because all descriptors and payloads
 # remain immutable; selection below still demands exclusive actual native index semantics.
 unused=sorted(set(range(len(A)))-set(role_by_accessor))
 # All actual source payloads non-overlap, original inter-view and GLB BIN padding must be only known zero alignment bytes.
 order=sorted(range(len(V)),key=lambda i:V[i].get('byteOffset',0));cursor=0;pad=0
 for i in order:
  v=V[i];o=v.get('byteOffset',0);n=v['byteLength'];require(0<=o-cursor<=3 and not any(g.buf[cursor:o]),'Nontrivial/overlap/unknown binary gap');pad+=o-cursor;cursor=o+n
 require(0<=d['buffers'][0]['byteLength']-cursor<=3 and not any(g.buf[cursor:]),'Nonzero or large final gap')
 pad+=d['buffers'][0]['byteLength']-cursor
 rows=[];all_idx=[];seen=set()
 for mi,m in enumerate(d['meshes']):
  for pi,p in enumerate(m['primitives']):
   ai=p['indices'];a=A[ai];ct=a['componentType'];x=g.array(ai).ravel();hi=int(x.max());lo=int(x.min());n=len(x)
   require(ct in (5121,5123,5125)and 0<=lo<=hi<np.iinfo(x.dtype).max,'Forbidden restart index maximum');require(a.get('min',[lo])==[lo]and a.get('max',[hi])==[hi],'Actual native source min/max mismatch')
   all_idx.append((mi,pi,ai,ct,n,hi))
   if ct!=5125:continue
   # Qualified actual UInt32 targets only if all actual values below the UInt16 reserved maximum. Unknown wide streams stay exact.
   if hi>=65535:continue
   vi=a['bufferView'];v=V[vi]
   require(ai not in seen and role_by_accessor[ai]==['indices']and vr[vi]==[('accessor',ai)],'Selected source index/accessor/view aliased or non-index use')
   require(a['type']=='SCALAR' and a.get('byteOffset',0)==0 and not a.get('normalized',False)and v.get('target')==34963 and 'byteStride'not in v and v['byteLength']==n*4,'Selected source layout not tightly packed dedicated uint32 index view')
   require(np.array_equal(np.asarray(x,'<u2').astype('<u4'),x),'Selected source index width truncates')
   seen.add(ai);rows.append({'meshID':mi,'primitiveID':pi,'meshName':m.get('name',''),'nodeNames':[q.get('name','')for q in d['nodes'] if q.get('mesh')==mi],'accessorID':ai,'bufferViewID':vi,'actualSourceComponentType':ct,'actualQualifiedOutputComponentType':5123,'actualCount':n,'actualMinimum':lo,'actualMaximum':hi,'actualSourceNumericIndexU32SHA256':sha(np.asarray(x,'<u4').tobytes()),'actualSourceByteCount':n*4,'actualNewLogicalByteCount':n*2,'actualTheoreticalByteSavings':n*2})
 require(rows,'No qualified dedicated selected Uint32 stream')
 return g,rows,order,pad,all_idx,unused
