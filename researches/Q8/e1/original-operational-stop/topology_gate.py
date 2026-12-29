#!/usr/bin/env python3
"""Compare neutral-rest triangle GLB assets through decoded glTF accessors.
A machine-readable correspondence test, not a likeness/performance score.
Python 3.9+, standard library; no code from either asset is executed.
"""
import argparse, array, hashlib, json, math, struct, sys
from pathlib import Path

FORM={5120:'b',5121:'B',5122:'h',5123:'H',5125:'I',5126:'f'}
WIDTH={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}
class GLB:
 def __init__(self,path):
  self.raw=Path(path).read_bytes()
  if len(self.raw)<20:raise ValueError('truncated GLB')
  m,v,size=struct.unpack_from('<4sII',self.raw);self.bin=None;self.doc=None
  if m!=b'glTF' or v!=2 or size!=len(self.raw):raise ValueError('not a valid GLB2 header')
  k=12
  while k<size:
   n,t=struct.unpack_from('<I4s',self.raw,k);k+=8
   if k+n>size:raise ValueError('truncated chunk')
   if t==b'JSON':self.doc=json.loads(self.raw[k:k+n])
   if t==b'BIN\x00':self.bin=memoryview(self.raw)[k:k+n]
   k+=n
  if self.doc is None or self.bin is None:raise ValueError('requires JSON and embedded BIN')
 def node(self,name):
  found=[v for v in self.doc.get('nodes',[]) if v.get('name')==name and 'mesh' in v]
  if len(found)!=1:raise ValueError('expected exactly one named mesh node: '+name)
  return found[0]
 def values(self,i):
  a=self.doc['accessors'][i];width=WIDTH[a['type']];fmt=FORM[a['componentType']];count=a['count']
  S=struct.Struct('<'+str(width)+fmt)
  def read(view,off,st,n,stype):
   b=self.doc['bufferViews'][view]
   if b.get('buffer',0)!=0:raise ValueError('external/multiple buffers unsupported')
   stride=b.get('byteStride',st);start=b.get('byteOffset',0)+off
   if stride<stype.size or (n and off+(n-1)*stride+stype.size>b['byteLength']):raise ValueError('invalid accessor bounds')
   return [stype.unpack_from(self.bin,start+j*stride) for j in range(n)]
  out=read(a['bufferView'],a.get('byteOffset',0),S.size,count,S) if 'bufferView' in a else [(0,)*width]*count
  if 'sparse' in a:
   sp=a['sparse'];si=sp['indices'];sv=sp['values'];dt=FORM[si['componentType']]
   if dt not in ('B','H','I'):raise ValueError('invalid sparse indices')
   ST=struct.Struct('<'+dt);ix=read(si['bufferView'],si.get('byteOffset',0),ST.size,sp['count'],ST);vv=read(sv['bufferView'],sv.get('byteOffset',0),S.size,sp['count'],S)
   for (j,),value in zip(ix,vv):out[j]=value
  if a.get('normalized',False):
   cap={'b':127,'B':255,'h':32767,'H':65535}.get(fmt)
   if cap is None:raise ValueError('invalid normalized component')
   out=[tuple(max(-1,x/cap) for x in row) for row in out]
  return out
 def sample(self,name,primitive):
  n=self.node(name);m=self.doc['meshes'][n['mesh']];p=m['primitives'][primitive]
  if p.get('mode',4)!=4 or 'KHR_draco_mesh_compression' in p.get('extensions',{}):raise ValueError('requires decoded triangle primitive')
  at=p['attributes'];pos=self.values(at['POSITION']);idx=[v[0] for v in self.values(p['indices'])] if 'indices' in p else list(range(len(pos)))
  if len(idx)%3 or (idx and (min(idx)<0 or max(idx)>=len(pos))):raise ValueError('invalid triangle topology')
  bones=None if 'skin' not in n else [self.doc['nodes'][i].get('name') for i in self.doc['skins'][n['skin']]['joints']]
  return dict(pos=pos,idx=idx,attrs=at,bones=bones,morphs=m.get('extras',{}).get('targetNames',None),targets=[sorted(x) for x in p.get('targets',[])])
def digest(vals,code):
 b=array.array(code,vals)
 if sys.byteorder!='little':b.byteswap()
 return hashlib.sha256(b.tobytes()).hexdigest()
def normal(p,q,r):
 u=[b-a for a,b in zip(p,q)];v=[b-a for a,b in zip(p,r)]
 return (u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0])
def main(args):
 a,b=GLB(args.old),GLB(args.new);A,B=a.sample(args.node,args.primitive),b.sample(args.node,args.primitive)
 reports={};checks={}
 for n,blob,q in [('old',a,A),('new',b,B)]:
  reports[n]={'assetSHA':hashlib.sha256(blob.raw).hexdigest(),'vertices':len(q['pos']),'triangles':len(q['idx'])//3,'decodedIndexSHA':digest(q['idx'],'I'),'morphTargets':len(q['targets'])}
 checks['sameTopology']=len(A['pos'])==len(B['pos']) and A['idx']==B['idx']
 checks['sameMorphSlots']=A['targets']==B['targets'] and A['morphs']==B['morphs']
 if A['bones'] is not None or B['bones'] is not None:
  checks['sameNamedJointPalette']=A['bones']==B['bones'] and A['bones'] is not None and all(isinstance(x,str) and x for x in A['bones']) and len(set(A['bones']))==len(A['bones'])
 for att in args.keep:
  if att not in A['attrs'] or att not in B['attrs']:checks[att]=False;continue
  x,y=a.values(A['attrs'][att]),b.values(B['attrs'][att]);checks[att]=x==y
 if checks['sameTopology']:
  ds=[math.dist(x,y) for x,y in zip(A['pos'],B['pos'])];reports['shapeDelta']={'maxObjectUnits':max(ds,default=0),'rmsObjectUnits':math.sqrt(sum(x*x for x in ds)/max(1,len(ds)))}
  if args.fold_gate:
   gross=collapse=skip=0;ids=A['idx']
   for j in range(0,len(ids),3):
    u=normal(*(A['pos'][i] for i in ids[j:j+3]));v=normal(*(B['pos'][i] for i in ids[j:j+3]));n=sum(x*x for x in u);nn=sum(x*x for x in v)
    if n<=1e-24:skip+=1;continue
    if nn<=1e-24:collapse+=1
    elif sum(x*y for x,y in zip(u,v))<=0:gross+=1
   reports['localFoldScreen']={'over90deg':gross,'newNearZeroArea':collapse,'ignoredExistingDegenerate':skip};checks['localFoldScreen']=not (gross or collapse)
 reports.update(node=args.node,primitive=args.primitive,checks=checks,passed=all(checks.values()));return reports
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('old');p.add_argument('new');p.add_argument('--node',required=True);p.add_argument('--primitive',type=int,default=0);p.add_argument('--keep',action='append',default=[],metavar='ATTRIBUTE',help='require exactly equal decoded per-vertex attribute; repeatable');p.add_argument('--fold-gate',action='store_true',help='screen rest shapes in identical local pose; unsuitable for large intentional rotations')
 try:
  r=main(p.parse_args());print(json.dumps(r,sort_keys=True,indent=2));sys.exit(0 if r['passed'] else 1)
 except (ValueError,KeyError,IndexError,struct.error,OSError) as e:
  print(json.dumps({'error':str(e)}));sys.exit(2)

