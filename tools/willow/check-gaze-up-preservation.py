"""Ordinary glTF additive GazeUp source revision: compare actual old
stored arrays and old semantic animation weights, not reconstructed data."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'base/qa'))
from topology_gate import GLB
old,new,out=map(Path,sys.argv[1:4]);A,B=GLB(old),GLB(new)
def acc(g,i):
 d=g.doc['accessors'][i];dtype={5120:'i1',5121:'u1',5122:'<i2',5123:'<u2',5125:'<u4',5126:'<f4'}[d['componentType']]
 if d['type']=='MAT4':
  assert d['componentType']==5126 and 'sparse'not in d
  v=g.doc['bufferViews'][d['bufferView']];off=v.get('byteOffset',0)+d.get('byteOffset',0);stride=v.get('byteStride',64)
  raw=b''.join(bytes(g.bin[off+stride*j:off+stride*j+64])for j in range(d['count']))
 else:raw=np.asarray(g.values(i),dtype=np.dtype(dtype)).tobytes()
 return d['type'],d['componentType'],d['count'],d.get('normalized',False),raw
def named(g):return {q['name']:q for q in g.doc['nodes']}
N,M=named(A),named(B);assert N.keys()==M.keys() and len(N)==len(A.doc['nodes'])==len(B.doc['nodes'])
def node_base(g,n):
 d=named(g)[n];return {k:v for k,v in d.items()if k not in ('mesh','skin','children','weights')},[g.doc['nodes'][i]['name']for i in d.get('children',[])]
assert all(node_base(A,n)==node_base(B,n)for n in N)
names=[n for n in N if 'mesh'in N[n]];assert len(names)==215 and names==[n for n in M if 'mesh'in M[n]]
expected={name+' '+str(s)for s in [-1,1]for name in ['Iris dark limbus','Iris blue','Pupil','Lower iris blush','Upper specular light']};added=[];arrays=0
for n in names:
 a=A.doc['meshes'][N[n]['mesh']];b=B.doc['meshes'][M[n]['mesh']]
 pa=a['primitives'][0];pb=b['primitives'][0];na=A.sample(n,0)['morphs']or [];nb=B.sample(n,0)['morphs']or []
 assert nb==na+(['GazeUp']if n in expected else []),n
 assert a.get('weights',[])==b.get('weights',[])[:len(na)] and all(v==0 for v in b.get('weights',[])[len(na):])
 assert N[n].get('weights',[])==M[n].get('weights',[])[:len(na)]and all(v==0 for v in M[n].get('weights',[])[len(na):])
 assert pa.get('mode',4)==pb.get('mode',4)
 assert A.doc['materials'][pa['material']]==B.doc['materials'][pb['material']]
 x=A.doc['skins'][N[n]['skin']];y=B.doc['skins'][M[n]['skin']]
 assert [A.doc['nodes'][i]['name']for i in x['joints']]==[B.doc['nodes'][i]['name']for i in y['joints']]
 assert acc(A,x['inverseBindMatrices'])==acc(B,y['inverseBindMatrices'])
 assert acc(A,pa['indices'])==acc(B,pb['indices']);arrays+=1
 assert pa['attributes'].keys()==pb['attributes'].keys()
 for k,i in pa['attributes'].items():assert acc(A,i)==acc(B,pb['attributes'][k]),(n,k);arrays+=1
 assert len(pa.get('targets',[]))==len(na) and len(pb.get('targets',[]))==len(nb)
 for x,y in zip(pa.get('targets',[]),pb.get('targets',[])):
  assert x.keys()==y.keys()
  for k,i in x.items():assert acc(A,i)==acc(B,y[k]),(n,k);arrays+=1
 if n in expected:
  t=pb['targets'][-1];assert set(t)=={'POSITION','NORMAL'};added.append(n)
  x=np.asarray(B.values(t['POSITION']));assert np.allclose(x[:,1],.006*1.22,atol=2e-6,rtol=0);assert np.max(np.abs(x[:,0]))<2e-7
  skin=B.sample(n,0);j=np.asarray(B.values(skin['attrs']['JOINTS_0']));w=np.asarray(B.values(skin['attrs']['WEIGHTS_0']))
  assert np.allclose(np.where(j==skin['bones'].index('Head'),w,0).sum(1),1,atol=2e-6,rtol=0)
assert set(added)==expected
def semantic(g,a):
 records={}
 for channel in a['channels']:
  target=channel['target'];n=g.doc['nodes'][target['node']]['name'];path=target['path'];s=a['samplers'][channel['sampler']];how=s.get('interpolation','LINEAR')
  if path=='weights':
   names=g.sample(n,0)['morphs'];v=np.asarray(g.values(s['output']),dtype='<f4').reshape(len(g.values(s['input'])),len(names))
   for i,name in enumerate(names):records[n,path,name]=(acc(g,s['input']),v[:,i].tobytes(),how)
  else:records[n,path]=(acc(g,s['input']),acc(g,s['output']),how)
 return records
CA={a['name']:a for a in A.doc['animations']};CB={a['name']:a for a in B.doc['animations']};assert set(CB)-set(CA)=={'Upward gaze'}and len(CA)==12
newzero=0;oldtracks=0
for name,a in CA.items():
 x=semantic(A,a);y=semantic(B,CB[name]);assert all(y[k]==v for k,v in x.items()),name;oldtracks+=len(x)
 for k in set(y)-set(x):assert k[-1]=='GazeUp'and np.count_nonzero(np.frombuffer(y[k][1],'<f4'))==0;newzero+=1
q=semantic(B,CB['Upward gaze']);active=[k for k in q if k[-1]=='GazeUp']
assert len(active)==10 and {k[0]for k in active}==expected
assert all(np.array_equal(np.frombuffer(q[k][1],'<f4'),np.array([0,0,1,1,0],'<f4'))for k in active)
for k in set(q)-set(active):assert k[-1]=='CalmGaze'and not np.count_nonzero(np.frombuffer(q[k][1],'<f4'))
r={'baselineSHA256':hashlib.sha256(A.raw).hexdigest(),'candidateSHA256':hashlib.sha256(B.raw).hexdigest(),'actualMeshes':len(names),'oldMeshArraysExact':arrays,'newOpticalTargets':sorted(added),'newTargetArrays':20,'oldAnimationClips':len(CA),'oldSemanticTracksExact':oldtracks,'newExplicitZeroOldClipTracks':newzero,'newClip':'Upward gaze','newActiveGazeTracks':len(active),'allNewPositionsPureHead':True,'actualVerticalDisplacementM':.006*1.22}
out.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
