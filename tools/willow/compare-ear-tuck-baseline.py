"""Compare actual role-only upper left drape edit. Old GLB is R44b;
old real 10-pose reports are from the unchanged R43b stand/cloth
geometry and clips. Confirm exact old hair/pose semantic correspondence.
"""
import sys,json,hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'base/qa'))
from topology_gate import GLB
from hair_pose_manifest import manifest,read_pose
old,new,prior,oldroot,newroot,out=map(Path,sys.argv[1:]);A,B,P=(GLB(p)for p in [old,new,prior])
name='Front drape lock -1 solid';scope={name,'Front drape lock -1 parting ink','Front drape lock -1 strand ink'}
def nodes(g):return {v['name']:v for v in g.doc['nodes']if 'mesh'in v}
def parts(g,n):
 v=g.node(n);p=g.doc['meshes'][v['mesh']]['primitives'][0]
 q={k:g.values(i)for k,i in p['attributes'].items()};q['indices']=g.values(p['indices'])
 for j,t in enumerate(p.get('targets',[])):
  for k,i in t.items():q[f'{j}:{k}']=g.values(i)
 return q,g.doc['materials'][p['material']]
def used_binding(g,n):
 s=g.sample(n,0);ns=s['bones'];q=s['attrs'];ji=g.values(q['JOINTS_0']);w=g.values(q['WEIGHTS_0'])
 used={j for ids,weights in zip(ji,w)for j,v in zip(ids,weights)if v>0}
 skin=g.doc['skins'][g.node(n)['skin']];a=g.doc['accessors'][skin['inverseBindMatrices']];assert a['type']=='MAT4'and a['componentType']==5126
 v=g.doc['bufferViews'][a['bufferView']];off=v.get('byteOffset',0)+a.get('byteOffset',0);stride=v.get('byteStride',64)
 return {ns[j]:bytes(g.bin[off+stride*j:off+stride*j+64])for j in used}
a,b=nodes(A),nodes(B);assert a.keys()==b.keys();changes={}
for n in sorted(a):
 x,m=parts(A,n);y,t=parts(B,n);assert x.keys()==y.keys()and m==t,n
 changed={k for k in x if x[k]!=y[k]}
 if changed:assert n in scope and changed=={'POSITION','NORMAL'},(n,changed);changes[n]=sorted(changed)
 if n not in scope:assert used_binding(A,n)==used_binding(B,n),n
assert changes.keys()==scope
def clips(g):
 q={}
 for an in g.doc['animations']:
  for h in an['channels']:
   v=h['target'];n=g.doc['nodes'][v['node']]['name'];s=an['samplers'][h['sampler']]
   q[an['name'],n,v['path']]=(g.values(s['input']),g.values(s['output']),s.get('interpolation','LINEAR'))
 return q
ca,cb,cp=clips(A),clips(B),clips(P);assert ca.keys()==cb.keys()
ch=[k for k in ca if ca[k]!=cb[k]]
assert len(ch)==4 and all(k[0]=='Cloth turn and rest'and k[1].startswith('hairstrand7_')and k[2]=='rotation'for k in ch)
# Previous R43b true posed reports are valid for old R44b stand/cloth body.
posed_clips={'standing','greet','offer','Cloth turn and rest'}
assert all(ca[k]==v for k,v in cp.items()if k[0]in posed_clips)
def strip_old_morph(g,n):
 x,_=parts(g,n);return {k:v for k,v in x.items()if ':'not in k}
om,orr=manifest(oldroot,prior);nm,nrr=manifest(newroot,new);assert orr.keys()==nrr.keys()
u=np.array(B.values(B.sample(name,0)['attrs']['TEXCOORD_0']))[:,1]
v0=np.array(A.sample(name,0)['pos']);v1=np.array(B.sample(name,0)['pos']);delta=np.linalg.norm(v0-v1,axis=1);assert not np.any(delta[u>=.43])
motion=[]
for k in sorted(orr):
 x=read_pose(oldroot/k,om,orr);y=read_pose(newroot/k,nm,nrr);X={v['name']:v for v in x['meshes']};Y={v['name']:v for v in y['meshes']};assert X.keys()==Y.keys()
 for n in X:
  assert strip_old_morph(P,n)==strip_old_morph(A,n),n
  assert X[n]['indices']==Y[n]['indices']
  if n!=name:assert X[n]['positions']==Y[n]['positions'],(k,n)
 d=np.linalg.norm(np.asarray(X[name]['positions']).reshape(-1,3)-np.asarray(Y[name]['positions']).reshape(-1,3),axis=1)
 motion.append({'file':k,'otherActualPosedMeshesExact':len(X)-1,'changedDrapeFreeTailMaxM':float(d[u>=.43].max()),'changedDrapeTipMaxM':float(d[u>.87].max())})
 assert motion[-1]['changedDrapeFreeTailMaxM']<.012
layers=[]
for label in ['layers-standing','layers-turn085']:
 a,b=[json.loads((root/(label+'.json')).read_text())for root in [oldroot,newroot]]
 X,Y=[{(v['a'],v['b']):v for v in doc['pairs']}for doc in [a,b]];assert X.keys()==Y.keys()
 assert all(X[k]['bothFreePairs']==Y[k]['bothFreePairs']and X[k]['bothFreeOuterCandidate']==Y[k]['bothFreeOuterCandidate']for k in X)
 change=[(k,X[k]['total'],Y[k]['total'])for k in X if X[k]['total']!=Y[k]['total']]
 assert change==[(('Cream crown',name),248,188)],change
 layers.append({'pose':label,'old':a['summary'],'new':b['summary'],'changedEntityPairs':change,'everyBothFreeActualIDExact':True})
report={'oldSHA':hashlib.sha256(A.raw).hexdigest(),'newSHA':hashlib.sha256(B.raw).hexdigest(),'priorPoseSourceSHA':hashlib.sha256(P.raw).hexdigest(),'oldUnchangedMeshGeometryAttrsMaterialsUsedSkin':len(nodes(A))-len(changes),'localChanges':changes,'changedTracks':ch,'restDrapeChangedPoints':int((delta>1e-7).sum()),'maxRestMoveM':float(delta.max()),'freeRestTailExact':True,'motion':motion,'layers':layers}
out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
