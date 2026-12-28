import numpy as np, scipy.sparse as sp, json, struct, hashlib
from scipy.spatial import cKDTree
from collections import defaultdict
from pathlib import Path
c=json.loads(Path('tasks/pilot/profile/pilot-neutral-quads.json').read_text())
r=json.loads(Path('study/rest-cage.json').read_text())
low=np.asarray(r['low'])
F=np.array(c['faces']); I=np.array(r['index']).reshape(-1,3)
V=len(low); Ce=sp.csr_matrix((np.full(F.size,.25),(np.repeat(np.arange(len(F)),4),F.ravel())),shape=(len(F),V))
edgefaces=defaultdict(list); incident=[[] for i in range(V)];edges=list()
for fi,f in enumerate(F):
 for a,b in zip(f,np.roll(f,-1)):
  k=tuple(sorted((a,b)));edgefaces[k].append(fi)
  incident[a].append(fi)
edges=list(edgefaces); ei={x:i for i,x in enumerate(edges)}; el=[[] for i in range(V)]
for ed,(a,b) in enumerate(edges):el[a].append(ed);el[b].append(ed)
# exact linear CC1 evaluator, append in true order.
def rows(res,n):
 rr,cc,v=[],[],[]
 for i,row in enumerate(res):
  for j,x in row.items():rr.append(i);cc.append(j);v.append(x)
 return sp.csr_matrix((v,(rr,cc)),shape=(len(res),n))
new=[]
for i in range(V):
 f=incident[i];n=len(f);row=defaultdict(float);row[i]+=(n-3)/n
 for j in f:
  for k in F[j]:row[k]+=1/(4*n*n)
 for ed in el[i]:
  for k in edges[ed]:row[k]+=1/(n*n)
 new.append(row)
for a,b in edges:
 row=defaultdict(float);row[a]+=.25;row[b]+=.25
 for f in edgefaces[a,b]:
  for k in F[f]:row[k]+=.0625
 new.append(row)
for f in F:new.append(dict.fromkeys(f,.25))
S=rows(new,V);assert np.max(abs(S@low-np.array(r['high'])))<1e-12
raw=Path('study/baseline.glb').read_bytes();n=struct.unpack_from('<I',raw,12)[0];J=json.loads(raw[20:20+n]);off=20+n+8; B=raw[off:]
def read(i):
 a=J['accessors'][i];v=J['bufferViews'][a['bufferView']];dt=np.dtype({5126:'<f4',5123:'<u2',5125:'<u4',5121:'u1'}[a['componentType']]);w={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}[a['type']]
 return np.ndarray((a['count'],w),dt,buffer=B,offset=v.get('byteOffset',0)+a.get('byteOffset',0),strides=(v.get('byteStride',w*dt.itemsize),dt.itemsize)).copy()
P=read(212);N=read(213);assert np.array_equal(P,np.asarray(r['high'],np.float32));assert np.array_equal(read(223).ravel(),I.ravel())
parts={a['name']:J['meshes'][a['mesh']]['primitives'][0] for a in J['nodes'] if 'mesh' in a}
opt=np.concatenate([read(m['attributes']['POSITION']) for k,m in parts.items() if k not in ('Torso','Legs','Coat','Pistol','Hair','Temporal_roots','Face')])
dopt=cKDTree(opt).query(P)[0]*1000
# lock entire true inner orbital loops (2..) and oral, nose, ear control loops.
fixed=set()
for name,rings in c['loops'].items():
 if name.startswith('Orbit'):rings=rings[2:]
 for ring in rings:fixed.update(ring)
fixed=set(fixed)
# High optical seat clearance and exact morph position support. Preserve high points within 2.5mm of all pig/optic / current nonzero position morph.
morph=read(221); md=np.linalg.norm(morph.astype(float),axis=1)
highfixed=(dopt<=2.5)|(md>1e-9)
fixed.update(S[highfixed].nonzero()[1])
# All low vertices support is on +Z-facing skin from topological regions; not a side/back contour.
x,y,z=low.T*1000
rawcand=((abs(x)>10)|(y>1547))&(abs(x)<68)&(y>1478)&(y<1610)&(z>17)
cand=rawcand.copy();cand[list(fixed)]=False
print('raw',rawcand.sum(),'free',cand.sum(),'high fixed',highfixed.sum(),'morph nonzero',np.sum(md>1e-9),'opt proximity',np.sum(dopt<=2.5))
changed=(S[:,cand].getnnz(1)>0)
print('high support',changed.sum(),'nonzero morph overlap',np.sum(changed&(md>1e-9)))
print('free Y distribution',[(q,int(np.sum(cand&(y>=q)&(y<q+10)))) for q in range(1480,1620,10)])
# Export chart diagnostics
np.savez('study/fair-input.npz',P=P,N=N,I=I,low=low,free=cand,highfixed=highfixed,highSupport=changed,dopt=dopt)
sp.save_npz('study/cc1-linear.npz',S)
