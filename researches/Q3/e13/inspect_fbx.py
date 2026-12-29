"""Read-only binary FBX archive inventory; no code/texture execution or full extraction.
Relevant standard object arrays are decoded with explicit limits.
"""
from pathlib import Path
from dataclasses import dataclass
import struct,zlib,hashlib,zipfile,json,os,stat,collections,sys
import numpy as np
D=Path(__file__).resolve().parent
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb')as f:
  for x in iter(lambda:f.read(2**20),b''):h.update(x)
 return h.hexdigest()
def text(s):
 return s.decode('utf-8','replace').split('\x00\x01')[0] if isinstance(s,bytes)else str(s)
@dataclass
class Node:
 name:str
 props:list
 kids:list
 def first(self,k):return next((n for n in self.kids if n.name==k),None)
 def value(self,k,default=None):
  n=self.first(k);return n.props[0]if n and n.props else default
class FBX:
 def __init__(self,raw):
  self.r=raw;assert raw[:23]==b'Kaydara FBX Binary  \x00\x1a\x00','Not binary FBX'
  self.ver=struct.unpack_from('<I',raw,23)[0];self.hdr='<QQQB'if self.ver>=7500 else'<IIIB';self.hs=struct.calcsize(self.hdr)
  self.roots=[];i=27
  while i+self.hs<=len(raw):
   e,n,p,k=struct.unpack_from(self.hdr,raw,i)
   if not e:break
   if not(i+self.hs+k<=e<=len(raw)):raise ValueError('bad root span')
   name=raw[i+self.hs:i+self.hs+k].decode()
   if name in ('Objects','Connections','GlobalSettings','Takes','Definitions'):
    a,nxt=self.node(i);assert nxt==e;self.roots.append(a)
   i=e
 def prop(self,i,end):
  r=self.r;t=chr(r[i]);i+=1;f={'Y':'<h','C':'<?','I':'<i','F':'<f','D':'<d','L':'<q'}
  if t in f:
   n=struct.calcsize(f[t]);v=struct.unpack_from(f[t],r,i)[0];return v,i+n
  if t in ('S','R'):
   n=struct.unpack_from('<I',r,i)[0];i+=4;assert i+n<=end
   if t=='S':return r[i:i+n],i+n
   return {'binaryBytes':n},i+n
  if t in ('f','d','l','i','b','c'):
   n,encoding,encn=struct.unpack_from('<III',r,i);i+=12;assert i+encn<=end
   dt=np.dtype({'f':'<f4','d':'<f8','l':'<i8','i':'<i4','b':'u1','c':'u1'}[t]);size=n*dt.itemsize
   if size>96*2**20:raise ValueError('Array exceeds bounded inspection size')
   data=r[i:i+encn]
   if encoding==1:
    dec=zlib.decompressobj();data=dec.decompress(data,size+1);assert dec.eof and len(data)==size
   elif encoding!=0:raise ValueError('unknown array encoding')
   assert len(data)==size
   return np.frombuffer(data,dtype=dt),i+encn
  raise ValueError('unknown FBX property '+t)
 def node(self,i,depth=0):
  if depth>64:raise ValueError('FBX nested too deeply')
  r=self.r;e,n,p,k=struct.unpack_from(self.hdr,r,i);assert e!=0 and e<=len(r) and i+self.hs+k+p<=e
  name=r[i+self.hs:i+self.hs+k].decode('utf8','replace');i+=self.hs+k;end=i+p;props=[]
  # Ignore embedded Video/Content blobs, don't decode executable/texture content.
  for j in range(n):
   v,i=self.prop(i,end);props.append(v)
  assert i==end;ch=[]
  while i+self.hs<=e:
   ne,_,_,_=struct.unpack_from(self.hdr,r,i)
   if ne==0:i+=self.hs;break
   a,i=self.node(i,depth+1);ch.append(a)
  if i!=e:raise ValueError(f'node mismatch {name} {i} {e}')
  return Node(name,props,ch),e
 def tree(self,k):return next((n for n in self.roots if n.name==k),Node(k,[],[]))
def properties(node):
 if node is None:return {}
 p=node.first('Properties70');return {text(x.props[0]):[text(v)if isinstance(v,bytes)else v for v in x.props[4:]]for x in p.kids if x.name=='P'and len(x.props)>=4} if p else {}
def polies(pi):
 end=np.flatnonzero(pi<0);assert len(end)and end[-1]==len(pi)-1
 ar=pi.astype(np.int64);ar[ar<0]=-ar[ar<0]-1
 start=np.r_[0,end[:-1]+1];return [ar[i:j+1]for i,j in zip(start,end)]
