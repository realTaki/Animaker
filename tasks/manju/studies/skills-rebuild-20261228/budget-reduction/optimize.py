"""One endpoint-exact semantic topology reduction on the frozen actual GLB.
Structured rings and guarded QEM outside explicitly protected source regions."""
import sys,json,struct,hashlib,heapq,time,collections,copy
from pathlib import Path
import numpy as np
D,O,R=map(Path,sys.argv[1:4]);src=D/'manju-rebuild.glb';expected='f0bdb9c45d722cc6333d8211ef24bb41a090a807d85f3791aae7cc9e5ddd77dc'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(src)==expected
sys.path.insert(0,str(R/'base/qa'))
from posed_glb import PosedGLB
old=PosedGLB(src); j=copy.deepcopy(old.doc); blob=bytearray(old.file.bin); started=time.monotonic()
def add_array(data,old_accessor):
 a=copy.deepcopy(j['accessors'][old_accessor]);dt={5126:'<f4',5125:'<u4',5123:'<u2',5121:'u1'}[a['componentType']]
 assert 'sparse' not in a and not a.get('normalized')
 data=np.asarray(data,dtype=dt);off=(len(blob)+3)//4*4;blob.extend(b'\0'*(off-len(blob)));raw=data.tobytes();blob.extend(raw)
 iv=len(j['bufferViews']);j['bufferViews'].append({'buffer':0,'byteOffset':off,'byteLength':len(raw)})
 a['bufferView']=iv;a.pop('byteOffset',None);a['count']=len(data)
 if 'min' in a:a['min']=np.min(data.reshape(len(data),-1),0).tolist()
 if 'max' in a:a['max']=np.max(data.reshape(len(data),-1),0).tolist()
 k=len(j['accessors']);j['accessors'].append(a);return k
def orientation(P,I,oldI):
 def vol(F):
  q=P[F];return float(np.einsum('ij,ij->i',q[:,0],np.cross(q[:,1],q[:,2])).sum()/6)
 sign0,sign1=np.sign(vol(oldI)),np.sign(vol(I))
 if sign0!=sign1:I=I[:,::-1].copy()
 return I
def sample(n,k):
 # Pick closest original rows to uniform stations; always exact first/last.
 a=np.unique(np.rint(np.linspace(0,n-1,k)).astype(int));assert a[0]==0 and a[-1]==n-1;return a
def around(n,k):
 # Retain physically meaningful axial corners; for 20/24/32 divisible axes include all.
 a=set(np.rint(np.arange(k)*n/k).astype(int)%n)
 if n%4==0:a.update([0,n//4,n//2,n*3//4])
 return np.array(sorted(a),int)
def sheet(nt,nw,rt,cw):
 rows=sample(nt,rt);cols=sample(nw,cw);oldN=nt*nw
 ring=len(cols);ns=len(rows);N=ring*ns
 ids=np.array([off+i*nw+k for off in (0,oldN) for i in rows for k in cols],int)
 I=[]
 for inside in (0,1):
  off=inside*N
  for i in range(ns-1):
   for k in range(ring-1):
    a=off+i*ring+k;b=a+1;c=a+ring;d=c+1
    I.extend([[a,c,b],[b,c,d]] if not inside else [[a,b,c],[b,d,c]])
 loop=[*range(ring),*[i*ring+ring-1 for i in range(1,ns)],*range(N-2,N-ring-1,-1),*[i*ring for i in range(ns-2,0,-1)]]
 for a,b in zip(loop,loop[1:]+loop[:1]):I.extend([[a,b,a+N],[b,b+N,a+N]])
 return ids,np.array(I)
def loft(nrow,nring,rows,cols):
 ids=np.array([i*nring+k for i in rows for k in cols]+[nrow*nring,nrow*nring+1],int);n=len(cols);r=len(rows)
 I=[]
 for i in range(r-1):
  for k in range(n):
   a=i*n+k;b=i*n+(k+1)%n;c=a+n;d=b+n
   I.extend([[a,b,c],[b,d,c]])
 for k in range(n):I.extend([[r*n,(k+1)%n,k],[r*n+1,(r-1)*n+k,(r-1)*n+(k+1)%n]])
 return ids,np.array(I)
def curl():
 # actual taperedLockData cap/root, 19 source rings each ten points + 2 exact poles.
 n0=19;n=10;rows=sample(19,11);r=len(rows)
 ids=np.array([i*n+k for i in rows for k in range(n)]+[190,191],int)
 return loft(n0,n,rows,np.arange(n))
def skirt():
 n=96;r0=6;rs=np.array([0,2,4,5]);r=len(rs);L0=r0*n;L=r*n
 ids=np.array([off+y*n+x for off in (0,L0) for y in rs for x in range(n)])
 I=[]
 for inner in (0,1):
  off=inner*L
  for rr in range(r-1):
   for ii in range(n):
    a=off+rr*n+ii;b=off+rr*n+(ii+1)%n;c=a+n;d=b+n
    I.extend([[a,b,c],[b,d,c]] if not inner else [[a,c,b],[b,c,d]])
 for rr in (0,r-1):
  for ii in range(n):
   a=rr*n+ii;b=rr*n+(ii+1)%n;c=a+L;d=b+L
   I.extend([[a,c,b],[b,c,d]] if rr==0 else [[a,b,c],[b,d,c]])
 return ids,np.array(I)
# Reuse actual Q4/e5 guarded QEM mechanics, adapt only placement/cost and source lineage.
from collections import Counter
qsrc=R/'researches/Q4/e5/code/hybrid/hybrid_qem.py'
text=qsrc.read_text().split('def qem(P,F,locked,target):',1)[1].split('\ndef main():',1)[0];text='def qem(P,F,locked,target,U,J,W):'+text
text=text.replace("origin=P[np.unique(F)].mean(0);","lineage=np.arange(len(P));origin=P[np.unique(F)].mean(0);")
text=text.replace("len(vf[i]&vf[j])==2","len(vf[i]&vf[j])==2 and np.linalg.norm(V[i]-V[j])<=9.0 and np.max(np.abs(U[lineage[i]]-U[lineage[j]]))<=.035 and np.array_equal(J[lineage[i]],J[lineage[j]]) and np.max(np.abs(W[lineage[i]]-W[lineage[j]]))<=1e-7")
a=text.index('  try:\n',text.index(' def options'));b=text.index('  zz=[]',a)
text=text[:a]+"  # Endpoint-only candidate; preserve the source row lineage (UV/skin/N unchanged).\n  opts.extend([(1,V[i].copy()),(2,V[j].copy())])\n"+text[b:]
text=text.replace("V[i]=x;Q[i]+=Q[j]","lineage[i]=lineage[j] if k==2 else lineage[i];V[i]=x;Q[i]+=Q[j]")
text=text.replace("Qout[lockmask]=P[oldids[lockmask]]","Qout[:]=P[lineage[oldids]];Qout[lockmask]=P[oldids[lockmask]]")
text=text.replace("return Qout,mp[T],ids,oldids,mp,history,","return Qout,mp[T],ids,oldids,mp,history,lineage[oldids],")
def key(a,b):return (a,b) if a<b else (b,a)
exec(compile(text,str(qsrc)+':endpoint-adapter','exec'))
(O/'qem-adapter.py').write_text(text)
def head_reduce(P,I,A):
 E=np.concatenate([I[:,[0,1]],I[:,[1,2]],I[:,[2,0]]]);u,c=np.unique(np.sort(E,axis=1),axis=0,return_counts=True);boundary=np.unique(u[c==1])
 _,iv,counts=np.unique(P,axis=0,return_inverse=True,return_counts=True);du=np.flatnonzero(counts[iv]>1)
 h=(1.6107-P[:,1])/.273; face=(h>=.48)&(h<=1.03)&(P[:,2]>.012);ear=(h>=.51)&(h<=.88)&(np.abs(P[:,0])>.072);neck=h>.94
 anchors=np.unique(np.r_[boundary,du,np.flatnonzero(face|ear|neck)]);protected=np.flatnonzero(np.isin(I,anchors).any(1));locked=np.unique(I[protected])
 Q,T,fids,oldids,mp,hist,sourceids,diag=qem(P,I,set(map(int,locked)),9600,A['TEXCOORD_0'],A['JOINTS_0'],A['WEIGHTS_0'])
 retain={int(f):k for k,f in enumerate(fids)};assert all(int(f) in retain for f in protected);assert np.array_equal(sourceids[T[[retain[int(f)] for f in protected]]],I[protected])
 assert np.array_equal(Q,P[sourceids])
 print('head',len(I),'->',len(T),'locked',len(locked),diag,flush=True)
 (O/'head-map.json').write_text(json.dumps({'protectedSourceTriCount':len(protected),'rawBoundaryVertices':len(boundary),'duplicateSourcePositionsVertices':len(du),'lockedSourceVertices':len(locked),'optimization':diag,'sourceIDs':sourceids.tolist(),'protectedSourceTriangleIDs':protected.tolist()},indent=2))
 return sourceids,T
records=[];selections={};changed=[]
for n,k,name,pr in old.surfaces():
 attr={key:old.array(a) for key,a in pr['attributes'].items()};P=attr['POSITION'];I=old.triangles(name,pr)
 nm=name.split('/')[0];mode='exact preserve';ids=np.arange(len(P));F=I
 if nm=='head':
  ids,F=head_reduce(P,I,attr);mode='protected endpoint QEM'
 elif nm.startswith('hair.fringe.'):
  ids,F=sheet(20,9,11,5);mode='ordered sheet rows/columns'
 elif nm.startswith('hair.rear.'):
  ids,F=sheet(27,9,15,5);mode='ordered sheet rows/columns'
 elif nm.startswith('hair.inner-pink.'):
  ids,F=sheet(18,7,10,5);mode='ordered sheet rows/columns'
 elif nm.startswith('hair.temple.long.'):
  ids,F=sheet(23,9,13,5);mode='ordered sheet rows/columns'
 elif nm.startswith(('hair.outer-swept-curl.','hair.inner-swept-curl.','hair.temple-swept-wing.')):
  ids,F=curl();mode='shared crescent exact rings, cap and section preserved'
 elif nm=='skirt.24-pleats.thick-hem':
  ids,F=skirt();mode='24 pleat circumferential and hem preserved; omit two redundant vertical stations'
 elif nm=='sailor-blouse.woven-body':
  ids,F=loft(9,32,np.arange(9),around(32,16));mode='broad torso circumference only'
 elif nm.startswith('blouse.sleeve.'):
  ids,F=loft(8,20,np.arange(8),around(20,12));mode='elbow and wrist longitudinal stations preserved'
 elif nm.startswith('leg.skin.'):
  ids,F=loft(8,24,np.arange(8),around(24,12));mode='hip/knee longitudinal stations preserved'
 elif nm.startswith('leg.knee-sock.'):
  ids,F=loft(7,24,np.arange(7),around(24,12));mode='knee/ankle longitudinal stations preserved'
 elif nm.startswith('loafer.upper.'):
  ids,F=loft(7,24,np.arange(7),around(24,16));mode='shoe cross-section; all arch/toe/heel stations preserved'
 elif nm.startswith('loafer.sole.'):
  ids,F=loft(3,24,np.arange(3),around(24,16));mode='shoe sole exact 3 longitudinal level stations'
 elif nm.startswith('loafer.vamp-strap.'):
  ids,F=loft(2,24,np.arange(2),around(24,16));mode='shoe vamp 2 exact ring stations'
 elif nm.startswith('sock.top-band.'):
  ids,F=loft(2,24,np.arange(2),around(24,12));mode='sock band exact two joint-adjacent stations'
 if mode!='exact preserve':
  assert len(ids)==len(np.unique(ids)) and ids.max()<len(P) and F.max()<len(ids)
  if nm!='head':
   # Ensure orientation using source world coordinates and same signed solid orientation.
   def vol(X,T):
    q=X[T];return float(np.einsum('ij,ij->i',q[:,0],np.cross(q[:,1],q[:,2])).sum())
   if np.sign(vol(P,I))!=np.sign(vol(P[ids],F)):F=F[:,::-1].copy()
  prim=j['meshes'][j['nodes'][n]['mesh']]['primitives'][k]
  for key,v in attr.items():prim['attributes'][key]=add_array(v[ids],pr['attributes'][key])
  prim['indices']=add_array(F.reshape(-1),pr['indices']);changed.append(name)
 selections[name]=ids.tolist()
 records.append({'name':name,'method':mode,'beforeV':len(P),'afterV':len(ids),'beforeT':len(I),'afterT':len(F),'attributeRowsExact':True})
# Compact all live accessors and interleaved/source image bufferViews. Preserve metadata;
# read back every referenced source animation and material/image byte.
live=set()
for me in j['meshes']:
 for p in me['primitives']:
  live.update(p['attributes'].values())
  if 'indices' in p:live.add(p['indices'])
  for t in p.get('targets',[]):live.update(t.values())
for sk in j.get('skins',[]):
 if 'inverseBindMatrices' in sk:live.add(sk['inverseBindMatrices'])
for an in j.get('animations',[]):
 for x in an['samplers']:live.update([x['input'],x['output']])
ids=sorted(live); amap={a:k for k,a in enumerate(ids)};access=[j['accessors'][i] for i in ids]
vset={a['bufferView'] for a in access}|{im['bufferView'] for im in j.get('images',[]) if 'bufferView' in im};vmap={v:k for k,v in enumerate(sorted(vset))}
newblob=bytearray();views=[]
for key in sorted(vset):
 v=copy.deepcopy(j['bufferViews'][key]);off=v.get('byteOffset',0);raw=blob[off:off+v['byteLength']]
 newblob.extend(b'\0'*((-len(newblob))%4));v['byteOffset']=len(newblob);newblob.extend(raw);views.append(v)
for a in access:a['bufferView']=vmap[a['bufferView']]
for me in j['meshes']:
 for p in me['primitives']:
  p['attributes']={k:amap[v] for k,v in p['attributes'].items()}
  if 'indices' in p:p['indices']=amap[p['indices']]
  for t in p.get('targets',[]):
   for k,v in t.items():t[k]=amap[v]
for sk in j.get('skins',[]):
 if 'inverseBindMatrices' in sk:sk['inverseBindMatrices']=amap[sk['inverseBindMatrices']]
for an in j['animations']:
 for x in an['samplers']:x['input']=amap[x['input']];x['output']=amap[x['output']]
for im in j.get('images',[]):
 if 'bufferView' in im:im['bufferView']=vmap[im['bufferView']]
newblob.extend(b'\0'*((-len(newblob))%4));j['buffers'][0]['byteLength']=len(newblob);j['accessors']=access;j['bufferViews']=views
js=json.dumps(j,separators=(',',':')).encode();js+=b' '*((-len(js))%4)
p=O/'manju-semantic-reduced.glb';p.write_bytes(struct.pack('<4sII',b'glTF',2,12+8+len(js)+8+len(newblob))+struct.pack('<I4s',len(js),b'JSON')+js+struct.pack('<I4s',len(newblob),b'BIN\0')+newblob)
new=PosedGLB(p);oldsurf={x[2]:x[3] for x in old.surfaces()};newsurf={x[2]:x[3] for x in new.surfaces()}
assert set(oldsurf)==set(newsurf)
for name,op in oldsurf.items():
 np0=newsurf[name];ii=selections[name]
 assert op['material']==np0['material']
 for k,a in op['attributes'].items(): assert np.array_equal(old.array(a)[ii],new.array(np0['attributes'][k])),(name,k)
 if name not in changed:assert np.array_equal(old.triangles(name,op),new.triangles(name,np0))
for attr in ['nodes','materials','textures','samplers','scenes','scene']:assert old.doc[attr]==new.doc[attr],attr
for a,b in zip(old.doc['skins'],new.doc['skins']):
 assert {k:v for k,v in a.items() if k!='inverseBindMatrices'}=={k:v for k,v in b.items() if k!='inverseBindMatrices'}
 assert np.array_equal(old.array(a['inverseBindMatrices']),new.array(b['inverseBindMatrices']))
for a,b in zip(old.doc['animations'],new.doc['animations']):
 assert a['name']==b['name'] and a['channels']==b['channels']
 for x,y in zip(a['samplers'],b['samplers']):
  assert x['interpolation']==y['interpolation']
  for k in ['input','output']:assert np.array_equal(old.array(x[k]),new.array(y[k]))
def imagebytes(glb,im):
 if 'uri' in im:return im['uri'].encode()
 v=glb.doc['bufferViews'][im['bufferView']];s=v.get('byteOffset',0);return bytes(glb.file.bin[s:s+v['byteLength']])
for a,b in zip(old.doc['images'],new.doc['images']):assert imagebytes(old,a)==imagebytes(new,b)
(O/'selection-map.json').write_text(json.dumps(selections,separators=(',',':')))
receipt={'sourceSHA256':expected,'candidateSHA256':sha(p),'candidateBytes':p.stat().st_size,'sourceBytes':src.stat().st_size,'parts':records,'totalBeforeT':sum(r['beforeT'] for r in records),'totalAfterT':sum(r['afterT'] for r in records),'verticesBefore':sum(r['beforeV'] for r in records),'verticesAfter':sum(r['afterV'] for r in records),'allSelectedNativeAttributesExact':True,'allNodesSkinsClipsMaterialValuesImageBytesExact':True,'sourceQEMFileSHA256':sha(qsrc),'elapsedSeconds':time.monotonic()-started}
(O/'reduction-receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps({k:v for k,v in receipt.items() if k!='parts'},indent=2),flush=True)
