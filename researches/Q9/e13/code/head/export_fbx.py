from opt_head import *
from scipy.spatial import cKDTree
from collections import Counter,defaultdict
class Span:
 def __init__(self,raw,off,fmt='<IIIB'):
  self.raw=raw;self.off=off;self.fmt=fmt;self.hs=struct.calcsize(fmt);end,self.count,self.plen,k=struct.unpack_from(fmt,raw,off)
  self.end=end;self.name=raw[off+self.hs:off+self.hs+k];self.prop0=off+self.hs+k;self.prop=raw[self.prop0:self.prop0+self.plen]
  i=self.prop0+self.plen;self.kids=[]
  while i+self.hs<=end and struct.unpack_from(fmt,raw,i)[0]!=0:
   x=Span(raw,i,fmt);self.kids.append(x);i=x.end
  self.tail=raw[i:end];assert self.tail in (b'',b'\0'*self.hs);assert i+len(self.tail)==end
 def path(self,parts):
  x=self
  for name in parts:x=next(k for k in x.kids if k.name==name.encode())
  return x
 def objid(self):
  return struct.unpack_from('<q',self.prop,1)[0] if self.prop[:1]==b'L' else struct.unpack_from('<i',self.prop,1)[0] if self.prop[:1]==b'I' else None
 def write(self,offset,mod):
  p=mod.get(self.off,self.prop);head=self.hs+len(self.name)+len(p);i=offset+head;ch=[]
  for k in self.kids:
   buf=k.write(i,mod);ch.append(buf);i+=len(buf)
  i+=len(self.tail)
  return struct.pack(self.fmt,i,self.count,len(p),len(self.name))+self.name+p+b''.join(ch)+self.tail
def readspans(raw):
 i=27;roots=[]
 while struct.unpack_from('<I',raw,i)[0]!=0:
  s=Span(raw,i);roots.append(s);i=s.end
 return roots,i
def repl(s,data):
 t=chr(s.prop[0]);assert t in 'ifd' and s.count==1
 dt=np.dtype({'i':'<i4','f':'<f4','d':'<f8'}[t]);b=np.asarray(data,dtype=dt).reshape(-1).tobytes();z=zlib.compress(b,6)
 return bytes([ord(t)])+struct.pack('<III',len(b)//dt.itemsize,1,len(z))+z
def flatten(F,corners,mats):
 return np.concatenate(F),np.concatenate(corners),np.asarray(mats)
def geom_faces(a,p):
 F=a['F'];C=a['corners'];M=a['mat'];old={i:q for q in p for i in q['oldFaces']};new={min(q['oldFaces']):q for q in p};f=[];c=[];m=[];oldRows=[]
 for i,poly in enumerate(F):
  if i in new:
   q=new[i]
   for tri,corner in zip(q['newFaces'],q['newCorners']):f.append(np.array(tri));c.append(np.array(corner));m.append(M[i]);oldRows.append(None)
  elif i not in old:f.append(poly);c.append(C[i]);m.append(M[i]);oldRows.append(i)
 return f,c,np.asarray(m),oldRows
def main():
 a=load('Akane');planfile=json.loads(Path('akane-plan.json').read_text());assert planfile['sourceSHA']==sha(a['raw']);p=planfile['patches'];assert len(p)==4
 raw=a['raw'];F,corner,mat,rows=geom_faces(a,p);n=len(a['g']['P']);used=np.unique(np.concatenate(F));oldUsed=np.unique(np.concatenate(a['F']));assert np.array_equal(oldUsed,np.arange(n))
 assert np.array_equal(np.setdiff1d(oldUsed,used),sorted(q['removedV']for q in p));remap=np.full(n,-1,int);remap[used]=np.arange(len(used));NF=[remap[x]for x in F];C=np.concatenate(corner)
 assert np.min(np.concatenate(NF))>=0
 roots,tail=readspans(raw);objs=next(x for x in roots if x.name==b'Objects');oid={k.objid():k for k in objs.kids if k.objid()is not None}
 mod={};changed=[];G=oid[a['body'].props[0]]
 def put(obj,keys,arr):
  node=obj.path(keys);assert node.count==1
  mod[node.off]=repl(node,arr);changed.append((obj.objid(),'/'.join(keys)))
 A=a['body'].value('Vertices').reshape(-1,3);put(G,('Vertices',),A[used])
 PI=np.concatenate([np.r_[f[:-1],-f[-1]-1]for f in NF]);put(G,('PolygonVertexIndex',),PI)
 # Each native FBX edge array entry points at the first polygon corner of an edge.
 # Preserve original directed crease value for all surviving old edges, newly added internal diagonals zero crease.
 es={};j=0
 for poly,old in zip(NF,F):
  for i,(u,v) in enumerate(zip(old,np.roll(old,-1))):
   k=edge(u,v)
   es.setdefault(k,j+i)
  j+=len(poly)
 put(G,('Edges',),list(es.values()));put(G,('LayerElementEdgeCrease','EdgeCrease'),[a['crease'].get(k,0.)for k in es])
 for layer,key in [('LayerElementNormal','NormalsIndex'),('LayerElementColor','ColorIndex'),('LayerElementUV','UVIndex')]:
  put(G,(layer,key),a['ci'][key][C])
 put(G,('LayerElementMaterial','Materials'),mat)
 # Keep shape channels/deformer records and all rest/shape/skin values exactly; remove only now-unreferenced control point rows.
 for q in a['sh']:
  ix=q.value('Indexes');ok=remap[ix]>=0;newix=remap[ix[ok]]
  assert len(newix)>0
  d=q.value('Vertices').reshape(-1,3);n=q.value('Normals').reshape(-1,3)
  for k,v0 in [('Indexes',newix),('Vertices',d[ok]),('Normals',n[ok])]:
   orig=q.value(k)
   if not np.array_equal(orig,np.asarray(v0).reshape(-1)):put(oid[q.props[0]],(k,),v0)
 for q in a['sk']:
  ix=q.value('Indexes');w=q.value('Weights')
  if ix is None:continue
  ok=remap[ix]>=0;newix=remap[ix[ok]];assert len(newix)>0
  if not np.array_equal(ix,newix):put(oid[q.props[0]],('Indexes',),newix)
  if not np.array_equal(w,w[ok]):put(oid[q.props[0]],('Weights',),w[ok])
 # Other property byte payloads remain exact, including node, material, connections and all unaffected geometry.
 output=raw[:27];i=27
 for r in roots:
  s=r.write(i,mod);output+=s;i+=len(s)
 # Standard FBX 7400 footer: 13 zero root terminator, 16-byte first footer marker, align16, version/footer bytes.
 foot=raw[tail:];assert foot[:13]==b'\0'*13;magic=foot[13:29];end0=tail+29;pad=(-end0)%16
 assert foot[29:29+pad]==b'\0'*pad and struct.unpack_from('<I',foot,29+pad)[0]==7400
 output+=b'\0'*13+magic+b'\0'*((-i-29)%16)+foot[29+pad:]
 # Direct fresh decode proves original boundary topology and exact preservation of surviving source channels.
 B=mesh_data(output);old=mesh_data(raw);X=B['Body'];Y=old['Body']
 assert len(X['P'])==len(used) and len(X['T'])==len(Y['T'])-8 and np.array_equal(X['P'],Y['P'][used])
 assert all(np.array_equal(F0,F1)for F0,F1 in zip(X['F'],NF))
 assert X['shapes'].keys()==Y['shapes'].keys() and all(np.array_equal(X['shapes'][k],Y['shapes'][k][used])for k in X['shapes'])
 assert X['mat']==Y['mat']
 for n,k in B.items():
  if n=='Body':continue
  j=old[n]
  for key in ['P','T','TU','TN','TM']:
   assert np.array_equal(k[key],j[key])
  assert k['shapes'].keys()==j['shapes'].keys() and all(np.array_equal(k['shapes'][s],j['shapes'][s])for s in k['shapes'])
 # Verify exact correlative source per-corner normal/UV/material streams on native reload.
 f2=FBX(output);b2=next(q for q in f2.tree('Objects').kids if q.props and q.props[0]==a['body'].props[0])
 for layer,key in [('LayerElementNormal','NormalsIndex'),('LayerElementColor','ColorIndex'),('LayerElementUV','UVIndex')]:
  assert np.array_equal(b2.first(layer).value(key),a['ci'][key][C])
 assert np.array_equal(b2.first('LayerElementMaterial').value('Materials'),mat)
 # Full property-byte audit independent of direct decoder's interpretation.
 r2,_=readspans(output);propMismatch=[]
 def compare(a,b,branch):
  assert a.name==b.name and len(a.kids)==len(b.kids) and a.count==b.count and a.tail==b.tail
  if a.prop!=b.prop:propMismatch.append(a.off);assert mod[a.off]==b.prop
  for x,y in zip(a.kids,b.kids):compare(x,y,branch+[a.name])
 for x,y in zip(roots,r2):compare(x,y,[])
 assert set(propMismatch)==set(mod)
 # Compare actual boundaries using original stable ids, including all preexisting degens. No extra incidence.
 def edges(F):
  ed=Counter(edge(u,v)for f in F for u,v in zip(f,np.roll(f,-1)))
  return {k for k,c in ed.items()if c==1},sum(c>2 for c in ed.values())
 assert edges(a['F'])==edges(F)
 # Source morph peak patch orientation and shape true maps: all old/new triangles no additional degenerate/flip.
 d=a['g']['shapes'];checks=0;bad=[]
 for patch in p:
  oldF=[a['F'][i] for i in patch['oldFaces']]
  t0=np.asarray([[f[0],f[j],f[j+1]]for f in oldF for j in range(1,len(f)-1)])
  t1=np.asarray(patch['newFaces'])
  for k,dp in [('neutral',np.zeros_like(Y['P'])),*d.items()]:
   coords=Y['P']+dp
   def normals(t):
    q=coords[t];return np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0])
   n0=normals(t0);n1=normals(t1);s0=np.linalg.norm(n0,axis=1);s1=np.linalg.norm(n1,axis=1);checks+=1
   # A source intentional collapsed/hidden card may collapse exactly; no new error when original actual state itself is singular.
   if s0.min()>1e-14 and (s1.min()<=1e-14 or np.any(n1@n0.mean(0)<=0)) and np.all(n0@n0.mean(0)>0):bad.append((k,patch['removedV']))
 assert not bad,bad
 dest=Path('Akane-PC-affine-opt.fbx');assert not dest.exists();dest.write_bytes(output)
 # Save exact source file only as private temporary for native loader comparison (original archive remains authoritative).
 Path('Akane-PC-original-exact.fbx').write_bytes(raw)
 report={'sourceSHA':sha(raw),'nativeCandidateSHA':sha(output),'sourceBytes':len(raw),'candidateBytes':len(output),'headTriangles':[len(Y['T']),len(X['T'])],'headControlVertices':[len(Y['P']),len(X['P'])],'nativeAllTriangles':[sum(len(x['T'])for x in old.values()),sum(len(x['T'])for x in B.values())],'perMaterialTriangles':[[(k,int((z['TM']==i).sum()))for i,k in enumerate(z['mat'])]for z in [Y,X]],'componentsChanged':dict(Counter(q['comp']for q in p)),'changedNativePropertyCount':len(mod),'exactSurvivingPositionsAndMorphs':True,'protectedNonSelectedMeshesExact':True,'removedVerticesCount':len(p),'nativeAllShapeChannels':len(X['shapes']),'allMorphPeakPatchChecks':checks,'oldAndNewBoundarySetsAndNonmanifoldCountsExact':True,'newLocalInversions':len(bad),'maxPatchGeoPlusSumMorphM':max(q['sumMorphErrorM']for q in p),'maxCornerError':max(max(q['cornerErr'].values())for q in p),'warning':'Only four optically planar interior fans; 8T is negligible. Native rig graph/index remap preserved; not a full production optimization.'}
 Path('native-export-receipt.json').write_text(json.dumps(report,indent=2)+'\n')
 print(report,flush=True)
if __name__=='__main__':main()
