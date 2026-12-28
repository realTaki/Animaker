"""Direct standard GLB binary old/fixed cap orientation and exact preservation.
No viewer, authoring-coordinate assumptions, or re-fitting."""
from pathlib import Path
from collections import defaultdict
import hashlib,json,importlib.util
import numpy as np
from glb_io import GLB
D=Path(__file__).parent
spec=importlib.util.spec_from_file_location("actual_audit",D/'actual-audit.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def topology(F):
 # exact actual indexed connected components, orientational edge incidence
 parent=np.arange(F.max()+1,dtype=int)
 def root(i):
  while i!=parent[i]:parent[i]=parent[parent[i]];i=parent[i]
  return int(i)
 for t in F:
  x=root(t[0])
  for u in t[1:]:parent[root(u)]=x
 groups=defaultdict(list)
 for i,t in enumerate(F):groups[root(t[0])].append(i)
 out=[]
 for ii in groups.values():
  f=F[ii];e=defaultdict(list)
  for tri in f:
   for u,v in zip(tri,np.roll(tri,-1)):
    e[tuple(sorted((int(u),int(v))))].append(int(u)<int(v))
  b=sum(len(v)==1 for v in e.values());nm=sum(len(v)>2 for v in e.values());sd=sum(len(v)==2 and v[0]==v[1] for v in e.values())
  out.append((ii,{'vertices':len(np.unique(f)), 'triangles':len(f),'edges':len(e),'boundary':b,'nonmanifold':nm,'sameDirected':sd,'Euler':len(np.unique(f))-len(e)+len(f)}))
 return out
def vol_centered(P,F):
 cen=P[np.unique(F)].mean(0);t=P[F]-cen
 return float(np.einsum('ij,ij->i',t[:,0],np.cross(t[:,1],t[:,2])).sum()/6)
def arm(file,prefix):
 old=GLB(D.parent/file);new=GLB(D/file)
 assert len(old.b)==len(new.b)
 assert set(old.j)==set(new.j)
 for k in old.j:
  if k!='accessors':assert old.j[k]==new.j[k],k
 allow={};oral={};expected={'upper_teeth':6,'lower_teeth':6,'tongue':1}
 for key,components in expected.items():
  ni=next(i for i,x in enumerate(new.j['nodes'])if x.get('name')==prefix+key)
  pr=new.prim(ni);op=old.prim(ni);assert pr==op
  idx=pr['indices'];allow[idx]='INDEX '+key;allow[pr['attributes']['NORMAL']]='NORMAL '+key
  for j,q in enumerate(pr['targets']):allow[q['NORMAL']]=f'MORPH_NORMAL {key} {j}'
  p=new.world(ni);f=new.faces(ni);fo=old.faces(ni);assert np.array_equal(np.sort(fo,axis=1),np.sort(f,axis=1))
  changed=np.any(f!=fo,axis=1);assert np.array_equal(f[changed],fo[changed][:,[0,2,1]]) # preserve starting vertex for these cap rows
  g0=topology(fo);g1=topology(f)
  assert len(g0)==len(g1)==components
  assert all(r['boundary']==r['nonmanifold']==r['sameDirected']==0 and r['Euler']==2 for _,r in g1)
  ds=np.array([new.world(ni,new.arr(pr['attributes']['POSITION']).astype(float)+new.arr(t['POSITION']).astype(float))-p for t in pr['targets']])
  states={}
  for n,w in a.states().items():
   P=p+np.einsum('i,ivc->vc',w,ds);vs=[vol_centered(P,f[ii])for ii,_ in g1];areas=np.linalg.norm(np.cross(P[f[:,1]]-P[f[:,0]],P[f[:,2]]-P[f[:,0]]),axis=1)/2
   assert min(vs)>0 and areas.min()>1e-14
   states[n]={'weights':w.tolist(),'componentSignedVolumesH3':vs,'minTriangleAreaH2':float(areas.min())}
  oral[key]={'node':ni,'triangleRowsReoriented':int(changed.sum()),'actualTopologyOld':[r for _,r in g0],'actualTopologyFixed':[r for _,r in g1],'all18ActualPoseStates':states}
 changed_accessors={}
 for i,(o,n) in enumerate(zip(old.j['accessors'],new.j['accessors'])):
  u=old.arr(i);v=new.arr(i)
  if u.tobytes()!=v.tobytes():
   assert i in allow,(i,'unexpected changed buffer');changed_accessors[i]={'kind':allow[i],'changedRows':int(np.any(u!=v,axis=1).sum())}
  if i not in allow:assert o==n
  else:assert {k:w for k,w in o.items()if k not in ('min','max')}=={k:w for k,w in n.items()if k not in ('min','max')}
 assert len(old.j['accessors'])==len(new.j['accessors'])
 # All byte changes in contiguous allowed buffer view intervals only.
 op=np.frombuffer(old.b,dtype=np.uint8);np0=np.frombuffer(new.b,dtype=np.uint8);ch=op!=np0;permitted=np.zeros(len(ch),bool)
 for i in allow:
  bv=new.j['bufferViews'][new.j['accessors'][i]['bufferView']];start=bv.get('byteOffset',0);permitted[start:start+bv['byteLength']]=True
 assert not np.any(ch&~permitted)
 return {'primarySHA256':sha(D.parent/file),'fixedSHA256':sha(D/file),'totalAccessors':len(new.j['accessors']),'changedAccessorArrays':changed_accessors,'changedBINByteCount':int(ch.sum()),'allOtherBINBytesExact':True,'allNodeMeshMaterialsTextureAnimationAndSceneDefinitionsExact':True,'allPositionAndPositionMorphArraysExact':True,'oral':oral}
out={file:arm(file,prefix)for file,prefix in [('Aplus.glb','Aplus_'),('B-modular-bare.glb','')]}
(D/'winding-readback.json').write_text(json.dumps(out,indent=2)+'\n')
for n,r in out.items():
 print(n,r['fixedSHA256'],r['totalAccessors'],len(r['changedAccessorArrays']),[(k,v['triangleRowsReoriented'],sum(t['sameDirected']for t in v['actualTopologyOld']),sum(t['sameDirected']for t in v['actualTopologyFixed'])) for k,v in r['oral'].items()])
