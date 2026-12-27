"""Ordinary glTF decoded stored-array regression for a revised existing Calm
target. Does not infer any stored relative morph by subtracting rounded endpoints."""
import json,hashlib,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'base/qa'))
from topology_gate import GLB
old,new,out=map(Path,sys.argv[1:4]);A,B=GLB(old),GLB(new)
expected={'Explicit low polygon head',*[part+' '+str(s) for s in [-1,1]for part in ['Physical eyelid ink','Upper lid fold','Warm eyebrow']]}
def accessor(g,i):
 d=g.doc['accessors'][i];dtype={5120:'i1',5121:'u1',5122:'<i2',5123:'<u2',5125:'<u4',5126:'<f4'}[d['componentType']]
 if d['type']=='MAT4':
  assert d['componentType']==5126 and 'sparse'not in d
  v=g.doc['bufferViews'][d['bufferView']];off=v.get('byteOffset',0)+d.get('byteOffset',0);stride=v.get('byteStride',64)
  raw=b''.join(bytes(g.bin[off+stride*j:off+stride*j+64])for j in range(d['count']))
 else:raw=np.asarray(g.values(i),dtype=np.dtype(dtype)).tobytes()
 return (d['type'],d['componentType'],d['count'],d.get('normalized',False),raw)
def mesh(g,n):
 v=g.node(n);p=g.doc['meshes'][v['mesh']]['primitives'][0];names=g.sample(n,0)['morphs']or []
 return p,names
def nodes(g):return {n['name']:{k:v for k,v in n.items()if k not in ['mesh','skin','children']}for n in g.doc['nodes']}
def kids(g):return {n['name']:[g.doc['nodes'][j]['name']for j in n.get('children',[])]for n in g.doc['nodes']}
assert nodes(A)==nodes(B)and kids(A)==kids(B)
N=[q['name']for q in A.doc['nodes']if'mesh'in q];assert N==[q['name']for q in B.doc['nodes']if'mesh'in q]
diff=[];arrays=0
for n in N:
 a,na=mesh(A,n);b,nb=mesh(B,n);assert na==nb and a['mode']==b['mode']and A.doc['materials'][a['material']]==B.doc['materials'][b['material']],n
 x=A.doc['skins'][A.node(n)['skin']];y=B.doc['skins'][B.node(n)['skin']]
 assert [A.doc['nodes'][i]['name']for i in x['joints']]==[B.doc['nodes'][i]['name']for i in y['joints']]
 assert accessor(A,x['inverseBindMatrices'])==accessor(B,y['inverseBindMatrices'])
 assert accessor(A,a['indices'])==accessor(B,b['indices']);arrays+=1
 assert a['attributes'].keys()==b['attributes'].keys()
 for k,v in a['attributes'].items():assert accessor(A,v)==accessor(B,b['attributes'][k]),(n,k);arrays+=1
 assert len(na)==len(a.get('targets',[]))==len(b.get('targets',[]))
 for name,x,y in zip(na,a.get('targets',[]),b.get('targets',[])):
  assert x.keys()==y.keys()
  for k,i in x.items():
   u,v=accessor(A,i),accessor(B,y[k]);assert u[:4]==v[:4]
   if u!=v:
    assert n in expected and name=='CalmGaze'and k in ['POSITION','NORMAL'],(n,name,k)
    diff.append((n,name,k))
    if k=='POSITION':
     p=np.asarray(A.values(i));q=np.asarray(B.values(y[k]));v=np.any(p!=q,1);j=np.asarray(B.values(b['attributes']['JOINTS_0']))[v];w=np.asarray(B.values(b['attributes']['WEIGHTS_0']))[v]
     bones=[B.doc['nodes'][i]['name']for i in B.doc['skins'][B.node(n)['skin']]['joints']]
     assert np.allclose(np.where(j==bones.index('Head'),w,0).sum(1),1,atol=2e-6,rtol=0)
   arrays+=1
assert set(diff)=={(n,'CalmGaze',k)for n in expected for k in ['POSITION','NORMAL']}
def animations(g):
 records={}
 for a in g.doc['animations']:
  for c in a['channels']:
   n=g.doc['nodes'][c['target']['node']]['name'];p=c['target']['path'];s=a['samplers'][c['sampler']]
   key=(a['name'],n,p);assert key not in records
   records[key]=(s.get('interpolation','LINEAR'),accessor(g,s['input']),accessor(g,s['output']))
 return records
anim=animations(A);assert anim==animations(B)
summary={'oldSHA':hashlib.sha256(A.raw).hexdigest(),'newSHA':hashlib.sha256(B.raw).hexdigest(),'meshes':len(N),'decodedMeshArrays':arrays,'changedStoredRelativeMorphArrays':diff,'unchangedActualMeshMaterialTransformsSkin':True,'animationChannelsExact':len(anim),'changedPositionsAllPureHead':True}
out.write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary))
