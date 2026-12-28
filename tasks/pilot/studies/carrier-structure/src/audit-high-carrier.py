from pathlib import Path
import numpy as np, json, struct, hashlib, sys,time
from scipy.spatial.transform import Rotation
sys.path.insert(0,'base/qa')
from strict_crossing_gate import exact,cross_exact
class Asset:
 def __init__(self,path):
  self.raw=Path(path).read_bytes();n=struct.unpack_from('<I',self.raw,12)[0];self.J=json.loads(self.raw[20:n+20]);self.B=self.raw[n+28:];self.nodes={v['name']:(i,v) for i,v in enumerate(self.J['nodes']) if 'mesh'in v};self.world=[None]*len(self.J['nodes'])
  parent={ch:i for i,a in enumerate(self.J['nodes']) for ch in a.get('children',[])}
  def world(i):
   if self.world[i] is not None:return self.world[i]
   n=self.J['nodes'][i]
   if 'matrix' in n:mat=np.asarray(n['matrix']).reshape(4,4).T
   else:
    mat=np.eye(4);mat[:3,:3]=Rotation.from_quat(n.get('rotation',[0,0,0,1])).as_matrix()@np.diag(n.get('scale',[1,1,1]));mat[:3,3]=n.get('translation',[0,0,0])
   self.world[i]=(world(parent[i])@mat) if i in parent else mat;return self.world[i]
  for i in range(len(self.world)):world(i)
 def arr(self,i):
  a=self.J['accessors'][i];v=self.J['bufferViews'][a['bufferView']];dt=np.dtype({5126:'<f4',5123:'<u2',5125:'<u4',5121:'u1'}[a['componentType']]);w={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}[a['type']]
  return np.ndarray((a['count'],w),dt,buffer=self.B,offset=v.get('byteOffset',0)+a.get('byteOffset',0),strides=(v.get('byteStride',w*dt.itemsize),dt.itemsize))
 def meshes(self):
  for name,(i,n) in self.nodes.items():
   prim=self.J['meshes'][n['mesh']]['primitives'][0]; yield name,prim,i,n
 def world_mesh(self,name,morph=0):
  i,n=self.nodes[name];prim=self.J['meshes'][n['mesh']]['primitives'][0];attrs=prim['attributes'];p=self.arr(attrs['POSITION']).astype(float);I=self.arr(prim['indices']).reshape(-1,3).astype(int)
  if morph and prim.get('targets'):p+=morph*self.arr(prim['targets'][0]['POSITION'])
  p4=np.c_[p,np.ones(len(p))]
  if 'skin' in n:
   S=self.J['skins'][n['skin']]; ib=self.arr(S['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1);mat=np.array([self.world[k] for k in S['joints']])@ib
   idx=self.arr(attrs['JOINTS_0']).astype(int);w=self.arr(attrs['WEIGHTS_0']).astype(float)
   p=np.einsum('vjik,vk,vj->vi',mat[idx],p4,w)[:,:3]
  else:p=(p4@self.world[i].T)[:,:3]
  return p,I
A=Asset('study/baseline.glb');B=Asset('study/high-carrier.glb')
changedI=[]
for i in range(len(A.J['accessors'])):
 if not np.array_equal(A.arr(i),B.arr(i)):changedI.append(i)
expect=set(map(int,json.load(open('study/high-carrier-export-receipt.json'))['onlyChangedAccessors']));assert set(changedI)==expect
JA=json.loads(json.dumps(A.J));JB=json.loads(json.dumps(B.J))
for i in changedI:
 for k in ('min','max'):JA['accessors'][i].pop(k,None);JB['accessors'][i].pop(k,None)
assert JA==JB
Pa,I=A.world_mesh('Face');Pb,J=B.world_mesh('Face');assert np.array_equal(I,J)
changed=np.any(Pa!=Pb,axis=1); sel=np.any(changed[I],axis=1)
print('actual rest world changes',changed.sum(),sel.sum(),flush=True)
def angles(P,pair):
 t=P[I]; v=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);n=v/np.linalg.norm(v,axis=1)[:,None];return np.degrees(np.arccos(np.clip(np.sum(n[pair[:,0]]*n[pair[:,1]],axis=1),-1,1)))
roi=np.load('study/high-carrier-solved.npz')['roiFacePairs']
result={'baselineSHA':hashlib.sha256(A.raw).hexdigest(),'candidateSHA':hashlib.sha256(B.raw).hexdigest(),'onlyChangedAccessors':changedI,'otherAccessorsAndJSONExact':True,'restWorldMovedVertices':int(changed.sum()),'restWorldAffectedTriangles':int(sel.sum()),'actualWorldROINormalTurn':{key:dict(p95=float(np.quantile(angles(P,roi),.95)),mean=float(angles(P,roi).mean()),over25=int((angles(P,roi)>25).sum())) for key,P in [('old',Pa),('new',Pb)]},'poseGates':[],'crossOtherRest':{}}
def pairs(P,idx,selected):return set(tuple(x) for x in exact(P,idx,selected).tolist())
for w in [0.,.5,1.]:
 p0,i=A.world_mesh('Face',w);p1,j=B.world_mesh('Face',w);assert np.array_equal(i,j)
 t0=p0[i];t1=p1[i];n0=np.cross(t0[:,1]-t0[:,0],t0[:,2]-t0[:,0]);n1=np.cross(t1[:,1]-t1[:,0],t1[:,2]-t1[:,0]);norm0=np.linalg.norm(n0,axis=1);norm1=np.linalg.norm(n1,axis=1)
 dot=np.sum(n0*n1,axis=1)/norm0/norm1
 base=pairs(p0,i,sel);cand=pairs(p1,i,sel)
 item=dict(mouthMorph=w,baselineAffectedStrict=len(base),candidateAffectedStrict=len(cand),added=len(cand-base),removed=len(base-cand),newDegenerate=int(((norm1<1e-12)&(norm0>=1e-12)).sum()),flips=int((dot<0).sum()),minNormalDot=float(dot[sel].min()))
 result['poseGates'].append(item);print(item,flush=True)
pigment={'Neutral_brow_1','Neutral_brow_2','Fine_raised_lid_crease','Fine_raised_lid_crease_1'}
# Exact unchanged triangles outside the moving domain by construction. Compare changed triangle contacts against other ordinary meshes (rest).
for name in A.nodes:
 if name=='Face' or name in pigment:continue
 op,oi=A.world_mesh(name)
 # Restrict only other triangles whose AABB matches merged affected carrier region; unchanged external attrs exact.
 world=np.vstack((Pa[I[sel].ravel()],Pb[I[sel].ravel()]));lo=world.min(0);hi=world.max(0);v=op[oi]
 test=((v.max(1)>=lo)&(v.min(1)<=hi)).all(1)
 if not test.any():continue
 a=set(tuple(x) for x in cross_exact(Pa,I,op,oi,selected_a=sel,selected_b=test).tolist());b=set(tuple(x) for x in cross_exact(Pb,I,op,oi,selected_a=sel,selected_b=test).tolist())
 if a or b:print(name,len(a),len(b),len(b-a),flush=True)
 result['crossOtherRest'][name]=dict(old=len(a),new=len(b),added=len(b-a),removed=len(a-b),testedOtherTriangles=int(test.sum()),newPairIDs=[list(x)for x in sorted(b-a)][:50])
result['pigmentGates']={}
for name in sorted(pigment):
 a,ii=A.world_mesh(name);b,j=B.world_mesh(name);assert np.array_equal(ii,j)
 if np.array_equal(a,b):
  result['pigmentGates'][name]={'unchanged':True};continue
 ps0=pairs(a,ii,np.ones(len(ii),bool));ps1=pairs(b,ii,np.ones(len(ii),bool))
 part={'selfOld':len(ps0),'selfNew':len(ps1),'selfAdded':len(ps1-ps0),'cross':{}}
 q=np.concatenate((a,b));lo=q.min(0);hi=q.max(0)
 for other in A.nodes:
  if other==name:continue
  u,ui=A.world_mesh(other);v,vi=B.world_mesh(other);assert np.array_equal(ui,vi)
  o=u[ui];n=v[vi];t=(((o.max(1)>=lo)&(o.min(1)<=hi)).all(1)|((n.max(1)>=lo)&(n.min(1)<=hi)).all(1))
  if not t.any():continue
  c0=set(tuple(x) for x in cross_exact(a,ii,u,ui,selected_b=t).tolist());c1=set(tuple(x) for x in cross_exact(b,ii,v,vi,selected_b=t).tolist())
  if c0 or c1:part['cross'][other]=dict(old=len(c0),new=len(c1),added=len(c1-c0),removed=len(c0-c1),newPairs=[list(x) for x in sorted(c1-c0)][:30])
 result['pigmentGates'][name]=part;print(name,part,flush=True)
Path('study/high-carrier-actual-gates.json').write_text(json.dumps(result,indent=2))
print('COMPLETE',result['actualWorldROINormalTurn'],sum(a['added'] for a in result['crossOtherRest'].values()),flush=True)
