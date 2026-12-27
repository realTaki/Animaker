"""Actual bilateral ear assembly structure, named-attribute preservation,
ten motion samples and five physical expression endpoints. Root overlap
with the head/scalp is counted explicitly; not a welded manifold claim."""
import sys,json,hashlib,collections,itertools
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[4]/'base/qa'))
from strict_crossing_gate import cross_exact,exact
from topology_gate import GLB
from hair_pose_manifest import manifest,read_pose
old,new,prior,oldroot,newroot,out=map(Path,sys.argv[1:])
A,B=map(GLB,[old,new]);H=lambda b:hashlib.sha256(b).hexdigest()
ears=[n+' '+str(s) for s in [-1,1] for n in ['Auricle','Inner ear helix','Inner ear cup']]
def nodes(g):return {n['name']:n for n in g.doc['nodes']}
def attrs(g,n):
 v=g.node(n);p=g.doc['meshes'][v['mesh']]['primitives'][0]
 q={k:g.values(i)for k,i in p['attributes'].items()};q['indices']=g.values(p['indices'])
 for j,t in enumerate(p.get('targets',[])):
  for k,i in t.items():q[f'{j}:{k}']=g.values(i)
 return q,g.doc['materials'][p['material']]
def bindings(g,n):
 v=g.node(n);s=g.sample(n,0);q=s['attrs'];j=g.values(q['JOINTS_0']);w=g.values(q['WEIGHTS_0']);used={i for ids,ws in zip(j,w)for i,a in zip(ids,ws)if a>0}
 sk=g.doc['skins'][v['skin']];a=g.doc['accessors'][sk['inverseBindMatrices']];view=g.doc['bufferViews'][a['bufferView']];off=view.get('byteOffset',0)+a.get('byteOffset',0);stride=view.get('byteStride',64)
 return {s['bones'][i]:bytes(g.bin[off+stride*i:off+stride*i+64])for i in used}
def clips(g):
 q={}
 for a in g.doc['animations']:
  for h in a['channels']:
   t=h['target'];s=a['samplers'][h['sampler']];q[a['name'],g.doc['nodes'][t['node']]['name'],t['path']]=(g.values(s['input']),g.values(s['output']),s.get('interpolation','LINEAR'))
 return q
na,nb=map(nodes,[A,B]);assert na.keys()==nb.keys()
total=0
for n in na:
 a,b=na[n],nb[n];assert {k:a.get(k)for k in ['translation','rotation','scale','matrix']}=={k:b.get(k)for k in ['translation','rotation','scale','matrix']},n
 if 'mesh'not in a:continue
 if n not in ears:assert attrs(A,n)==attrs(B,n) and bindings(A,n)==bindings(B,n),n;total+=1
 else:assert bindings(A,n)==bindings(B,n) and set(bindings(B,n))=={'Head'},n
assert total==209 and clips(A)==clips(B)
pm,pr=manifest(prior,old)
data=[]
def pack(q):return np.asarray(q['positions']).reshape(-1,3),np.asarray(q['indices']).reshape(-1,3)
def rest(g,q):
 r=g.sample(q['name'],0);assert r['idx']==q['indices'] and np.array_equal(np.asarray(r['pos']).reshape(-1),q['rest']),q['name']
def intersects(a,b):
 p,f=a;q,g=b
 if (p.max(0)<q.min(0)).any()or(q.max(0)<p.min(0)).any():return 0
 return len(cross_exact(p,f,q,g))
for glb,root in [(A,oldroot),(B,newroot)]:
 m,r=manifest(root,Path(old if glb is A else new));assert m['priorAssetSHA256']==H(A.raw);assert r.keys()==pr.keys()
 rows=[]
 for k in sorted(pr):
  q=read_pose(root/k,m,r);b=read_pose(prior/k,pm,pr);e={x['name']:x for x in q['meshes']};others={x['name']:x for x in b['meshes']}
  assert set(e)==set(ears);row=next(x for x in m['poses']if x['file']==k);assert row['priorSHA256']==pr[k]['sha256']
  assert row['verifiedUnrelatedPoseMeshes']==31
  for v in e.values():rest(glb,v)
  x={n:pack(v)for n,v in e.items()};y={n:pack(v)for n,v in others.items()};hair={n:z for n,z in y.items()if n in ['Cream crown','Inner scalp curtain']or n.endswith(' solid')};assert len(hair)==20
  selfc={n:len(exact(*v,np.ones(len(v[1]),bool)))for n,v in x.items()}
  headc={n:intersects(v,y['Explicit low polygon head'])for n,v in x.items()}
  pairs={a+' | '+b:intersects(x[a],x[b])for a,b in itertools.combinations(ears,2)}
  contacts={n+' | '+h:intersects(x[n],v)for n in ears for h,v in hair.items()}
  cloth={n+' | '+h:intersects(x[n],v)for n in ears for h,v in y.items()if h not in hair and h!='Explicit low polygon head'}
  rows.append({'file':k,'self':selfc,'head':headc,'earPairs':pairs,'hair':{k:v for k,v in contacts.items()if v},'apparel':{k:v for k,v in cloth.items()if v}})
  print(root.name,k,'self',sum(selfc.values()),'head',sum(headc.values()),'earParts',sum(pairs.values()),'hair',sum(contacts.values()),'apparel',sum(cloth.values()),flush=True)
 expressions=[]
 for row in m['expressions']:
  raw=(root/row['file']).read_bytes();assert H(raw)==row['sha256'];q=json.loads(raw);assert q['weights']==row['weights'] and q['name']==row['name']
  for a in q['meshes']:rest(glb,a)
  x={z['name']:pack(z)for z in q['meshes']};head={n:intersects(x[n],x['Explicit low polygon head'])for n in ears}
  expressions.append({'name':row['name'],'head':head})
  print(root.name,row['name'],'expression head contacts',head,flush=True)
 data.append({'assetSHA':H(glb.raw),'rows':rows,'expressions':expressions})
def manifold(n):
 p=B.sample(n,0);v=np.asarray(p['pos']).reshape(-1,3);f=np.asarray(p['idx']).reshape(-1,3);edges=collections.Counter(tuple(sorted((a,b)))for t in f for a,b in zip(t,np.roll(t,-1)))
 directed=collections.Counter((a,b)for t in f for a,b in zip(t,np.roll(t,-1)))
 assert set(edges.values())=={2} and all(directed[(a,b)]==directed[(b,a)]==1 for a,b in edges)
 ar=np.linalg.norm(np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]),axis=1);assert ar.min()>1e-12
 return {'vertices':len(v),'triangles':len(f),'edges':len(edges),'minDoubleAreaM2':float(ar.min()),'boxHeightMm':float((v[:,1].max()-v[:,1].min())*1000)}
for a,b in zip(data[0]['rows'],data[1]['rows']):
 assert a['file']==b['file']
 assert not any(b['self'].values()) and not any(b['earPairs'].values()) and not b['apparel']
 assert all(b['head'][n]==0 if not n.startswith('Auricle')else b['head'][n]<=a['head'][n] for n in ears)
 assert b['hair'].keys()<=a['hair'].keys() and all(v<=a['hair'][k]for k,v in b['hair'].items())
for a,b in zip(data[0]['expressions'],data[1]['expressions']):
 assert a['name']==b['name'] and all(b['head'][n]==0 if not n.startswith('Auricle')else b['head'][n]<=a['head'][n]for n in ears)
report={'oldSHA':H(A.raw),'newSHA':H(B.raw),'unchangedOtherMeshes':total,'unchangedClips':len(clips(B)),'newBilateralClosed2Incidence':{n:manifold(n)for n in ears if n.startswith('Auricle')},'scope':'Actual ten pose samples. Explicit intentional ear root/head/scalp contacts, not global welded or collision-free character.','oldAndNew':data}
out.write_text(json.dumps(report,indent=2)+'\n')
