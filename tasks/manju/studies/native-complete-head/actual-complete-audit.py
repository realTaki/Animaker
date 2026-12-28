"""Independent actual standard GLB binary readback: original visible front
fingerprint, exact coordinate weld of deliberately shared material seams,
physical facet-turn and first adjacent face bands, no geometric fit."""
from pathlib import Path
import sys,struct,json,collections,hashlib
import numpy as np
D=Path(__file__).resolve().parent;ST=D.parent.parent;sys.path.insert(0,str(ST.parents[1]/'base/qa'))
from strict_crossing_gate import exact,cross_exact
def read_glb(path):
 raw=path.read_bytes();jl,_=struct.unpack_from('<II',raw,12);j=json.loads(raw[20:20+jl]);n,_=struct.unpack_from('<II',raw,20+jl);buf=raw[28+jl:28+jl+n]
 def ac(i):
  a=j['accessors'][i];v=j['bufferViews'][a['bufferView']];dt=np.dtype({5126:'<f4',5123:'<u2',5125:'<u4'}[a['componentType']]);k={'SCALAR':1,'VEC2':2,'VEC3':3}[a['type']];return np.ndarray((a['count'],k),dtype=dt,buffer=buf,offset=v.get('byteOffset',0)+a.get('byteOffset',0),strides=(v.get('byteStride',dt.itemsize*k),dt.itemsize)).copy()
 out=[]
 for n in j['nodes']:
  m=j['meshes'][n['mesh']]['primitives'][0];out.append((n['name'],{k:ac(v)for k,v in m['attributes'].items()},ac(m['indices']).reshape(-1,3)))
 images=[]
 for i in j['images']:
  v=j['bufferViews'][i['bufferView']];o=v.get('byteOffset',0);images.append(hashlib.sha256(buf[o:o+v['byteLength']]).hexdigest())
 return hashlib.sha256(raw).hexdigest(),j,out,images
src,orig,og,imgs=read_glb(D.parent/'native-face.glb')
def stats(z):
 return {'count':len(z),'p95Deg':float(np.percentile(z,95))if len(z)else None,'maxDeg':float(max(z))if len(z)else None}
def audit(fp,repair):
 sha,g,groups,textures=read_glb(fp);p=[];f=[];start=0;gn=[];origRows=[]
 for j,(name,a,i) in enumerate(groups):
  p.append(a['POSITION'].astype(float));f.append(i+start);start+=len(p[-1]);gn.append(a['NORMAL'])
  if j<4:
   _,oa,oi=og[j];delta=a['POSITION'].astype(float)-oa['POSITION'].astype(float);changed=np.any(delta!=0,axis=1)
   assert np.array_equal(i,oi)and np.array_equal(a['TEXCOORD_0'],oa['TEXCOORD_0'])
   assert not np.any(delta[:,:2]) and not np.any(changed&(oa['POSITION'][:,1]<=.43))
   origRows.append({'primitive':name,'geometryChangedRows':int(changed.sum()),'normalChangedRows':int(np.any(a['NORMAL']!=oa['NORMAL'],axis=1).sum()),'indexExact':True,'uvExact':True,'maxPositionShiftH':float(np.linalg.norm(delta,axis=1).max())})
 assert textures==imgs and g['materials'][:2]==orig['materials']
 P=np.vstack(p);F=np.vstack(f);Q,ind=np.unique(P,axis=0,return_inverse=True);I=ind[F];E=collections.defaultdict(list)
 for k,t in enumerate(I):
  for a,b in zip(t,np.roll(t,-1)):E[tuple(sorted((int(a),int(b))))].append((k,int(a),int(b)))
 bad=[u for u,l in E.items()if len(l)>2 or len(l)==2 and l[0][1:]!=l[1][1:][::-1]];bd=[u for u,l in E.items()if len(l)==1];adj=collections.defaultdict(list)
 for a,b in bd:adj[a].append(b);adj[b].append(a)
 assert all(len(l)==2 for l in adj.values());todo=set(adj);loops=[]
 while todo:
  s=todo.pop();stack=[s];seen={s}
  while stack:
   for b in adj[stack.pop()]:
    if b not in seen:seen.add(b);todo.discard(b);stack.append(b)
  loops.append(len(seen))
 t=Q[I];N=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);A=np.linalg.norm(N,axis=1);N/=A[:,None];ranges=np.cumsum([0]+[len(i)for _,a,i in groups]);pair=collections.defaultdict(list);edgeWithin=collections.defaultdict(list);faceGroups=np.searchsorted(ranges[1:],np.arange(len(I)),side='right')
 for u,l in E.items():
  if len(l)!=2:continue
  a,b=[z[0]for z in l];j,k=faceGroups[[a,b]]
  phi=float(np.degrees(np.arccos(np.clip(N[a]@N[b],-1,1))))
  if j!=k:pair[tuple(sorted((int(j),int(k))))].append((a,b,phi))
  else:edgeWithin[int(j)].append((a,b,phi))
 vals={}
 for (j,k),items in pair.items():
  a=set(x if faceGroups[x]==j else y for x,y,_ in items);b=set(x if faceGroups[x]==k else y for x,y,_ in items)
  aj=[t for u,v,t in edgeWithin[j]if (u in a) !=(v in a)]
  ak=[t for u,v,t in edgeWithin[k]if (u in b) !=(v in b)]
  vals[f'{j}:{k}']={'physicalSeam':stats([t for a,b,t in items]),'firstAdjacentInteriorBandA':stats(aj),'firstAdjacentInteriorBandB':stats(ak)}
 # Exact stored shared seam normals, actual decoded data (not authoring claim).
 maps=[{tuple(v):n for v,n in zip(x,g0)}for x,g0 in zip(p,gn)];nm={}
 for j,k in pair:
  both=set(maps[j])&set(maps[k]);nm[f'{j}:{k}']={'exactSharedVertCount':len(both),'exactSameStoredNormalCount':sum(np.array_equal(maps[j][v],maps[k][v])for v in both)}
 strict=len(exact(Q,I,np.ones(len(I),bool)))
 cross={f'{j}:{k}':len(cross_exact(p[j],groups[j][2],p[k],groups[k][2]))for j in range(8)for k in range(j+1,8)}
 out={'scope':'Actual standard GLB decode, Float64 strict intersections including actual cross-primitives; strict does not test coplanar tangency/animation. Independent physical seam first band, true original authoring data verified separately. Static head with one deliberate neck base edge loop.','actualSha256':sha,'sourceNativeSha256':src,'actualPrimitiveNames':[x[0]for x in groups],'sourceFrontOriginalAttributes':origRows,'sourceOriginalTextureHashesExact':True,'sourceOriginalMaterialsExact':True,'rawVertices':len(P),'weldedVertices':len(Q),'actualTriangles':len(I),'boundaryLoops':loops,'Euler':len(Q)-len(E)+len(I),'wrongWindingNonmanifold':len(bad),'degenerate':int((A<=1e-12).sum()),'actualStrictGlobal':strict,'actualStrictBetweenEveryPrimitivePair':cross,'actualSharedSeamNormalAgreement':nm,'actualPhysicalSeamsAndNeighborBands':vals}
 expect=(3788,7496,78)if fp.parent.name=='rear3'else(3756,7430,80)
 assert len(Q)==expect[0] and len(I)==expect[1] and loops==[expect[2]] and not bad and strict==0 and sum(cross.values())==0 and (A>1e-12).all()
 assert sum(x['geometryChangedRows']for x in origRows)==(198 if repair else 0)
 return out
variants=[(False,D),(True,D/'cranial2'),(False,D/'rear3')]
if len(sys.argv)>1:variants=[x for x in variants if x[1].name==sys.argv[1]]
assert variants
for repair,dir in variants:
 o=audit(dir/'native-complete-head.glb',repair);(dir/'actual-complete-audit.json').write_text(json.dumps(o,indent=2)+'\n')
 print(o['actualSha256'],o['weldedVertices'],o['actualTriangles'],o['boundaryLoops'],'strict',o['actualStrictGlobal'],sum(o['actualStrictBetweenEveryPrimitivePair'].values()),'original',o['sourceFrontOriginalAttributes'],'main seam',o['actualPhysicalSeamsAndNeighborBands'].get('0:4'))
