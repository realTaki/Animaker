"""Independent exact per-channel sparse records vs typed payload interning. No semantic channel merge."""
import json,struct,hashlib,copy,numpy as np
from pathlib import Path
MAGIC=b'AMFBANK1'
def sig(r):return tuple((v['dtype'],tuple(v['shape']),v['sha256'])for v in r['fieldMeta'])
def sha(b):return hashlib.sha256(b).hexdigest()
def pack(s,intern):
 rows=[];pool=bytearray();shared={}
 def add(x):
  t=[len(pool),len(x)];pool.extend(x);return t
 for r,(fields,w)in zip(s['records'],s['payloads']):
  k=sig(r)
  if intern and k in shared:
   refs=shared[k]
   if tuple(bytes(pool[o:o+n])for o,n in refs)!=fields:raise ValueError('digest collision')
  else:
   refs=[add(v)for v in fields]
   if intern:shared[k]=refs
  # FullWeights and per-channel metadata retained independently in both arms.
  rows.append({'record':r,'fieldRefs':refs,'fullWeightsRef':add(w)})
 h={'format':'Animake original native encoded sparse shape payload diagnostic 1','nativeSourceFBX':s['spec']['SHA'],'nativeSourceAttrs':s['attrs'],'records':rows,'sourceClipBindings':s['clips'],'poolBytes':len(pool)}
 q=json.dumps(h,ensure_ascii=True,separators=(',',':'),allow_nan=False).encode();return MAGIC+struct.pack('<Q',len(q))+q+pool
class Bank:
 def __init__(self,data):
  if not data.startswith(MAGIC):raise ValueError('magic')
  n=struct.unpack_from('<Q',data,8)[0]
  if n>len(data)-16:raise ValueError('header')
  self.header=json.loads(data[16:16+n]);self.pool=memoryview(data)[16+n:];self.rows=self.header['records'];assert len(self.pool)==self.header['poolBytes']
  self.names=[v['record']['name']for v in self.rows];assert len(set(self.names))==len(self.names)
  self.lookup={n:i for i,n in enumerate(self.names)};self.override={}
 def readref(self,ref,m):
  o,n=ref
  if not isinstance(o,int)or not isinstance(n,int)or o<0 or n<0 or o+n>len(self.pool)or n!=m['bytes']:raise ValueError('range')
  v=self.pool[o:o+n]
  if sha(v)!=m['sha256'] or np.prod(m['shape'],dtype=np.int64)*np.dtype(m['dtype']).itemsize!=n:raise ValueError('payload checksum or shape')
  return v
 def get(self,i):
  if i in self.override:return self.override[i]
  z=self.rows[i];r=z['record'];fields=tuple(self.readref(ref,m)for ref,m in zip(z['fieldRefs'],r['fieldMeta']));fw=self.readref(z['fullWeightsRef'],r['fullWeightsMeta'])
  return r,fields,fw
 def detach_and_replace_actual(self,i,source_i):
  """Private COW diagnostic: change one slot to a different actual native field with the same typed shape.
  No original or file mutation; not a new evaluated target geometry."""
  r,orig,w=self.get(i);q,f,w0=self.get(source_i);assert [(x['dtype'],x['shape'])for x in r['fieldMeta']]==[(x['dtype'],x['shape'])for x in q['fieldMeta']]and bytes(w)==bytes(w0)
  new=copy.deepcopy(r);new['fieldMeta']=copy.deepcopy(q['fieldMeta']);new['nativeNonzeroDP']=q['nativeNonzeroDP']
  self.override[i]=(new,tuple(bytes(x)for x in f),bytes(w))
 def restore(self,i):del self.override[i]
 def row_digest(self,i):
  r,bs,w=self.get(i);return (r,tuple(sha(x)for x in bs),sha(w))
