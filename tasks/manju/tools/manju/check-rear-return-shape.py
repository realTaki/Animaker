"""Actual R85 ordinary asset gate: one directly authored back lining return;
all other mesh attributes/materials/TRS/animations exact, complete physical
assembly selected contacts exact, nine original true facial morphs. This is
not a global no-contact or dynamic hair/cloth guarantee.
"""
import argparse,hashlib,json,sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
p=argparse.ArgumentParser(description=__doc__);p.add_argument('prior_glb',type=Path);p.add_argument('candidate_glb',type=Path);p.add_argument('prior_audit',type=Path);p.add_argument('candidate_audit',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
base=Path(__file__).resolve().parents[4]/'base';sys.path.insert(0,str(base/'qa'));from topology_gate import GLB;from strict_crossing_gate import exact,mesh;from geometry_receipt import geometry_receipt
U,W=GLB(a.prior_glb),GLB(a.candidate_glb);target='hair_66_rose_central_fine_return'
def load(dir,n):return json.loads((dir/n).read_text())
D,E=load(a.prior_audit,'mesh-audit-input.json'),load(a.candidate_audit,'mesh-audit-input.json');H=load(a.prior_audit,'head-geometry.json');G=load(a.prior_audit,'garment-geometry.json')
assert D['F']==E['F'] and D['names']==E['names'] and len(D['P'])==73
assert H==load(a.candidate_audit,'head-geometry.json') and G==load(a.candidate_audit,'garment-geometry.json') and len(G)==13
assert {i for i,(v,z)in enumerate(zip(D['P'],E['P']))if v!=z}=={66};names=D['names']+[g['name']for g in G]+['head'];F=[np.asarray(f,int)for f in D['F']]+[np.asarray(g['F'],int)for g in G]+[np.asarray(H['faces'],int)];P0=[np.asarray(v,float)for v in D['P']]+[np.asarray(g['P'],float)for g in G]+[np.asarray(H['vertices'],float)];P1=[np.asarray(v,float)for v in E['P']]+P0[73:]
def meshes(g):return {n['name']:(n,g.doc['meshes'][n['mesh']]['primitives'][0])for n in g.doc['nodes']if 'mesh'in n}
def attrs(g,p):
 r={k:g.values(i)for k,i in p['attributes'].items()};r['indices']=g.values(p['indices'])if 'indices'in p else None
 for j,t in enumerate(p.get('targets',[])):
  for k,i in t.items():r[(j,k)]=g.values(i)
 return r
def anim(g):return [(n.get('name'),[(g.values(s['input']),g.values(s['output']),s.get('interpolation','LINEAR'))for s in n['samplers']],[(c['sampler'],c['target'])for c in n['channels']])for n in g.doc.get('animations',[])]
assert [{k:v for k,v in n.items()if k!='mesh'}for n in U.doc['nodes']]==[{k:v for k,v in n.items()if k!='mesh'}for n in W.doc['nodes']] and anim(U)==anim(W)
M0,M1=meshes(U),meshes(W);assert M0.keys()==M1.keys();physical={int(n.split('_')[1]):n for n in M0 if n.startswith('hair_')and not n.startswith('hair_detail_')};assert set(physical)==set(range(73));changed={};attr_total=0
for n,(_,p0)in M0.items():
 _,p1=M1[n];r0,r1=attrs(U,p0),attrs(W,p1);assert r0.keys()==r1.keys();attr_total+=len(r0);diff=[k for k in r0 if r0[k]!=r1[k]];assert U.doc['materials'][p0['material']]==W.doc['materials'][p1['material']],n
 if diff:changed[n]=sorted(diff)
assert changed=={target:['NORMAL','POSITION']}
# All 92 decorative meshes are byte-exact and the selected thin lining has no
# derived outline, ink or glint. Check actual exported sibling order, not a claim.
parent=[n for n in W.doc['nodes']if any(W.doc['nodes'][i].get('name')==target for i in n.get('children',[]))];assert len(parent)==1;children=[W.doc['nodes'][i].get('name')for i in parent[0]['children']];after=children[children.index(target)+1];assert after.startswith('hair_67_');assert sum(n.startswith('hair_detail_')for n in M0)==92
for g,P in [(U,P0),(W,P1)]:
 for i,n in physical.items():
  r=g.sample(n,0);assert np.array_equal(r['pos'],P[i])and np.array_equal(np.asarray(r['idx']).reshape(-1,3),F[i]),('Actual hair mismatch',n)
 r=g.sample('semantic_063_head',0);assert np.array_equal(r['pos'],P[86])and np.array_equal(np.asarray(r['idx']).reshape(-1,3),F[86])
# Actual ordinary primary uniform geometry, including local TRS conversion of scarf knot.
def world(g):
 ns=g.doc['nodes'];pp={i:j for j,n in enumerate(ns)for i in n.get('children',[])};cache={}
 def rec(i):
  if i in cache:return cache[i]
  n=ns[i];m=np.eye(4)
  if 'matrix'in n:m=np.asarray(n['matrix']).reshape(4,4).T
  else:m[:3,:3]=Rotation.from_quat(n.get('rotation',[0,0,0,1])).as_matrix()@np.diag(n.get('scale',[1,1,1]));m[:3,3]=n.get('translation',[0,0,0])
  if i in pp:m=rec(pp[i])@m
  cache[i]=m;return m
 return rec
err=0.;Gnames={g['name'].split('#')[0]for g in G}
for g in [U,W]:
 rec=world(g);seen=Counter()
 for j,n in enumerate(g.doc['nodes']):
  q=n.get('extras',{}).get('semanticName')
  if 'mesh'not in n or q not in Gnames:continue
  k=q+'#'+str(seen[q]);seen[q]+=1;i=names.index(k);r=g.sample(n['name'],0);m=rec(j);v=np.asarray(r['pos'])@m[:3,:3].T+m[:3,3];e=float(np.max(np.abs(v-P0[i])));err=max(err,e);assert e<4e-8 and np.array_equal(np.asarray(r['idx']).reshape(-1,3),F[i])
 assert sum(seen.values())==13
x,y=P0[66],P1[66];f=F[66];ids=np.flatnonzero(np.any(x!=y,axis=1));assert len(x)==350 and np.array_equal(ids,np.r_[np.arange(216,348),349])and np.array_equal(x[348],y[348]);A=x[f];B=y[f];u=np.cross(A[:,1]-A[:,0],A[:,2]-A[:,0]);v=np.cross(B[:,1]-B[:,0],B[:,2]-B[:,0]);al=np.linalg.norm(u,axis=1);bl=np.linalg.norm(v,axis=1);md=float(((u*v).sum(1)/(al*bl)).min());assert md>.79 and bl.min()>2e-12 and not len(exact(y,f,np.ones(len(f),bool)))
labels=np.repeat(np.arange(len(F)),[len(f)for f in F]);local=np.concatenate([np.arange(len(f))for f in F]);sel=labels==66

def pairs(P):
 off=np.cumsum([0]+[len(v)for v in P]);T=np.concatenate([f+off[i]for i,f in enumerate(F)]);q=exact(np.concatenate(P),T,sel);return {(int(i),int(local[a]),int(j),int(local[b]))for(a,b),(i,j)in zip(q,labels[q])}
p0,p1=pairs(P0),pairs(P1);assert len(p0)==677 and p0==p1 and all(i!=j and j<73 for i,x,j,y in p1)
# Read nine actual ordinary asset morph poses. They all retain the same full
# head geometry, and the corrected return has no new or previous strict head contact.
poses=[('neutral',{}),('blinkHalf',{'blinkHalf':1}),('blinkNear',{'blinkNear':1}),('mouthSmall',{'mouthSmall':1}),('mouthWide',{'mouthWide':1}),('blinkMix',{'blinkHalf':.5,'blinkNear':.5}),('blinkPartial',{'blinkHalf':.5}),('mouthMix',{'mouthSmall':.5,'mouthWide':.5}),('blinkMouth',{'blinkNear':.5,'mouthWide':.5})];pr={}
for name,w in poses:
 _,h1,f1,_=mesh(a.candidate_glb,'semantic_063_head',0,w);_,h0,f0,_=mesh(a.prior_glb,'semantic_063_head',0,w);assert np.array_equal(h0,h1)and np.array_equal(f0,f1)
 select=np.r_[np.ones(len(f),bool),np.zeros(len(f1),bool)]
 def crossing(p):
  q=exact(np.concatenate([p,h1]),np.concatenate([f,f1+len(p)]),select);return int((select[q[:,0]]!=select[q[:,1]]).sum())
 old,new=crossing(P0[66]),crossing(P1[66]);assert old==new==0;pr[name]=[old,new];print(name,old,new,flush=True)
def receipt(P):return geometry_receipt([dict(name=n,positions=v.reshape(-1).tolist(),indices=f.reshape(-1).tolist())for n,v,f in [('HEAD',P[86],F[86])]+list(zip(names[:73],P[:73],F[:73]))])
r0,r1=receipt(P0),receipt(P1);assert r0['sha256']=='cd91fcce3a76d62546f8b1e700f6aa710fba4285048ed279c9296abcf8b9f2cc' and r1['sha256']=='86966e25921b167be33551a63b582284995fd67d930c7533af1c7ba7724f6319'
report={'asset_sha256':hashlib.sha256(W.raw).hexdigest(),'asset_bytes':len(W.raw),'prior_asset_sha256':hashlib.sha256(U.raw).hexdigest(),'attrs_total':attr_total,'changed':changed,'materials_transform_color_UV_index_animation_exact':True,'decorations_exact':92,'attached_selected_decorations':0,'garment_world_roundoff_H':err,'head_and_garments_exact':True,'oldGeometryReceipt':r0,'newGeometryReceipt':r1,'changedRows':ids.tolist(),'newMinNormalDot':md,'newMinArea':float(bl.min()/2),'oldTip':P0[66][-1].tolist(),'newTip':P1[66][-1].tolist(),'selectedStrictPairsOld':len(p0),'selectedStrictPairsNew':len(p1),'samePairIDs':sorted(p1),'added':0,'removed':0,'selectedSelfHeadCloth':0,'pose_head_contacts':pr,'scope':'Only tested selected fixed physical return, all other parts retained exactly, nine sampled head morphs; no new global/dynamic collision claim.'};a.out.write_text(json.dumps(report,indent=2));print('PASS',report['asset_sha256'],len(p1),flush=True)
