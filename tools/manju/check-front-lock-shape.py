"""R84b role gate: actual ordinary assets, both physical audits, nine actual
head morph states, and exact selected hair/whole assembly crossings.
The only allowed increase is disclosed pre-existing sibling-layer transition
contact (NOT intentional root embedding), in -0.01<=meanY<0.10. The test
is not a global absence-of-crossings or a dynamics simulation.
"""
import argparse,hashlib,json,sys
from collections import Counter
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser(description=__doc__);p.add_argument('prior_glb',type=Path);p.add_argument('candidate_glb',type=Path);p.add_argument('prior_audit',type=Path);p.add_argument('candidate_audit',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
base=Path(__file__).resolve().parents[2]/'base';sys.path.insert(0,str(base/'qa'));sys.path.insert(0,str(base/'fitting'));from topology_gate import GLB;from strict_crossing_gate import exact,mesh;from geometry_receipt import geometry_receipt;from tangent_relax import closest_triangle
from scipy.spatial.transform import Rotation
U,W=GLB(a.prior_glb),GLB(a.candidate_glb);K={41,42,43,44};SIB={(41,42),(43,44)}
def load(dir,name):return json.loads((dir/name).read_text())
D,E=load(a.prior_audit,'mesh-audit-input.json'),load(a.candidate_audit,'mesh-audit-input.json');H=load(a.prior_audit,'head-geometry.json');G=load(a.prior_audit,'garment-geometry.json')
assert D['F']==E['F'] and D['names']==E['names'] and len(D['P'])==73
assert H==load(a.candidate_audit,'head-geometry.json') and G==load(a.candidate_audit,'garment-geometry.json') and len(G)==13
assert {i for i,(x,y) in enumerate(zip(D['P'],E['P']))if x!=y}==K
names=D['names']+[x['name']for x in G]+['head'];F=[np.asarray(f,int)for f in D['F']]+[np.asarray(g['F'],int)for g in G]+[np.asarray(H['faces'],int)]
P0=[np.asarray(x,float)for x in D['P']]+[np.asarray(g['P'],float)for g in G]+[np.asarray(H['vertices'],float)];P1=[np.asarray(x,float)for x in E['P']]+P0[73:]
# Exact ordinary GLB semantic buffers; no reliance on a renderer's reported count.
def meshes(g):return {n['name']:(n,g.doc['meshes'][n['mesh']]['primitives'][0])for n in g.doc['nodes']if 'mesh'in n}
def attrs(g,p):
 out={k:g.values(i)for k,i in p['attributes'].items()};out['indices']=g.values(p['indices'])if 'indices'in p else None
 for j,t in enumerate(p.get('targets',[])):
  for k,i in t.items():out[(j,k)]=g.values(i)
 return out
def anim(g):return [(n.get('name'),[(g.values(s['input']),g.values(s['output']),s.get('interpolation','LINEAR'))for s in n['samplers']],[(c['sampler'],c['target'])for c in n['channels']])for n in g.doc.get('animations',[])]
def node_meta(g):return [{k:v for k,v in n.items()if k!='mesh'}for n in g.doc['nodes']]
assert node_meta(U)==node_meta(W) and anim(U)==anim(W)
M0,M1=meshes(U),meshes(W);assert M0.keys()==M1.keys()
physical={int(n.split('_')[1]):n for n in M0 if n.startswith('hair_')and not n.startswith('hair_detail_')};assert set(physical)==set(range(73))
# The preceding physical mesh in a real exported hair group owns its successive derived details.
parents={}
for node in W.doc['nodes']:
 current=None
 for c in node.get('children',[]):
  n=W.doc['nodes'][c].get('name','')
  if n in physical.values():current=int(n.split('_')[1])
  elif n.startswith('hair_detail_'):assert current is not None;parents[n]=current
changed={};attr_count=0
for name,(_,p0)in M0.items():
 _,p1=M1[name];r0,r1=attrs(U,p0),attrs(W,p1);assert r0.keys()==r1.keys();attr_count+=len(r0);diff=[k for k in r0 if r0[k]!=r1[k]]
 assert U.doc['materials'][p0['material']]==W.doc['materials'][p1['material']],name
 if diff:
  assert name in [physical[i]for i in K]or parents.get(name)in K,('Unrelated mesh changed',name)
  assert set(diff)<= {'POSITION','NORMAL','COLOR_0'} and r0['indices']==r1['indices'],(name,diff);changed[name]=diff
assert {i for i in physical if physical[i]in changed}==K
for g,P in [(U,P0),(W,P1)]:
 for i,n in physical.items():
  r=g.sample(n,0);assert np.array_equal(r['pos'],P[i]) and np.array_equal(np.asarray(r['idx']).reshape(-1,3),F[i]),('Actual hair mismatch',n)
 r=g.sample('semantic_063_head',0);assert np.array_equal(r['pos'],P[86])and np.array_equal(np.asarray(r['idx']).reshape(-1,3),F[86])
# Validate actual garment world geometry including the scarf knot transform.
def world(g):
 nodes=g.doc['nodes'];parent={i:j for j,n in enumerate(nodes)for i in n.get('children',[])};cache={}
 def rec(i):
  if i in cache:return cache[i]
  n=nodes[i];m=np.eye(4)
  if 'matrix'in n:m=np.asarray(n['matrix']).reshape(4,4).T
  else:
   m[:3,:3]=Rotation.from_quat(n.get('rotation',[0,0,0,1])).as_matrix()@np.diag(n.get('scale',[1,1,1]));m[:3,3]=n.get('translation',[0,0,0])
  if i in parent:m=rec(parent[i])@m
  cache[i]=m;return m
 return rec
world_nearest=0.;Gnames={x['name'].split('#')[0] for x in G}
for g in [U,W]:
 map_world=world(g);seen=Counter()
 for j,n in enumerate(g.doc['nodes']):
  semantic=n.get('extras',{}).get('semanticName')
  if 'mesh'not in n or semantic not in Gnames:continue
  k=semantic+'#'+str(seen[semantic]);seen[semantic]+=1;i=names.index(k);r=g.sample(n['name'],0);m=map_world(j);v=np.asarray(r['pos'])@m[:3,:3].T+m[:3,3];err=float(np.max(np.abs(v-P0[i])));world_nearest=max(world_nearest,err);assert err<4e-8 and np.array_equal(np.asarray(r['idx']).reshape(-1,3),F[i]),(k,err)
 assert sum(seen.values())==13
# Explicit physical shape check, unchanged root and every indexed triangle.
quality={}
for i in K:
 x,y=P0[i],P1[i];mask=x[:,1]>=.10;assert np.array_equal(x[mask],y[mask]) and np.array_equal(x[:,1],y[:,1]);A=x[F[i]];B=y[F[i]];u=np.cross(A[:,1]-A[:,0],A[:,2]-A[:,0]);v=np.cross(B[:,1]-B[:,0],B[:,2]-B[:,0]);al=np.linalg.norm(u,axis=1);bl=np.linalg.norm(v,axis=1);dot=((u*v).sum(1)/(al*bl));assert bl.min()>2e-12 and dot.min()>0
 quality[names[i]]={'changedVertices':int(np.any(x!=y,axis=1).sum()),'minArea':float(bl.min()/2),'minNormalDot':float(dot.min()),'minAreaRatio':float((bl/al).min()),'maxAreaRatio':float((bl/al).max())}
 vo=exact(y,F[i],np.ones(len(F[i]),bool));assert not len(vo)
# Independent strict full selected assembly with exact object/face identities.
labels=np.repeat(np.arange(len(F)),[len(x)for x in F]);local=np.concatenate([np.arange(len(f))for f in F])

def pair_set(P):
 off=np.cumsum([0]+[len(v)for v in P]);T=np.concatenate([f+off[i]for i,f in enumerate(F)]);V=np.concatenate(P);sel=np.isin(labels,list(K));Q=exact(V,T,sel);return {(int(i),int(local[a]),int(j),int(local[b]))for (a,b),(i,j)in zip(Q,labels[Q])}
p0,p1=pair_set(P0),pair_set(P1);added=p1-p0;removed=p0-p1;assert all((i,j)in SIB for i,f,j,g in added)
head=lambda s:{q for q in s if q[0]==86 or q[2]==86};cloth=lambda s:{q for q in s if 73<=q[0]<86 or 73<=q[2]<86};sib=lambda s:{q for q in s if (q[0],q[2])in SIB}
assert not head(p0) and not head(p1) and len(cloth(p0))==726 and not cloth(p1)
assert p0-cloth(p0)-sib(p0)==p1-sib(p1)
def mean_y(P,q):i,a,j,b=q;return float((P[i][F[i][a]].mean(0)[1]+P[j][F[j][b]].mean(0)[1])/2)
def bins(P,s):
 y=[mean_y(P,q)for q in s];return [sum(v<-.01 for v in y),sum(-.01<=v<.1 for v in y),sum(v>=.1 for v in y)]
b0,b1=bins(P0,sib(p0)),bins(P1,sib(p1));assert len(p0)==2590 and len(p1)==1530 and len(added)==79 and len(removed)==1139
assert b0==[361,68,213]and b1==[0,95,213] and all(-.01<=mean_y(P1,q)<.10 for q in added)
assert {q for q in sib(p0)if mean_y(P0,q)>=.1}=={q for q in sib(p1)if mean_y(P1,q)>=.1}
poses=[('neutral',{}),('blinkHalf',{'blinkHalf':1}),('blinkNear',{'blinkNear':1}),('mouthSmall',{'mouthSmall':1}),('mouthWide',{'mouthWide':1}),('blinkMix',{'blinkHalf':.5,'blinkNear':.5}),('blinkPartial',{'blinkHalf':.5}),('mouthMix',{'mouthSmall':.5,'mouthWide':.5}),('blinkMouth',{'blinkNear':.5,'mouthWide':.5})]
pose_report={};selidx=sorted(K);v=np.concatenate([P1[i]for i in selidx]);offset=np.cumsum([0]+[len(P1[i])for i in selidx]);f=np.concatenate([F[i]+offset[j]for j,i in enumerate(selidx)])
for label,w in poses:
 _,ph,fh,_=mesh(a.candidate_glb,'semantic_063_head',0,w);_,qh,qf,_=mesh(a.prior_glb,'semantic_063_head',0,w);assert np.array_equal(ph,qh)and np.array_equal(fh,qf);T=np.concatenate([f,fh+len(v)]);select=np.r_[np.ones(len(f),bool),np.zeros(len(fh),bool)];C=exact(np.concatenate([v,ph]),T,select);q=int((select[C[:,0]]!=select[C[:,1]]).sum());assert q==0;pose_report[label]=q;print('pose',label,q,flush=True)
# Surface-anchored outline / pen ink / pigment: query actual parent triangles.
# Some intentional contacts between separate hair layers persist; these are
# attachment and single-detail gates, not an all-decoration cross-layer claim.
decorations=[]
for n in changed:
 if n not in parents:continue
 i=parents[n];x=U.sample(n,0);y=W.sample(n,0);v0=np.asarray(x['pos']);v1=np.asarray(y['pos']);f0=np.asarray(x['idx']).reshape(-1,3);f1=np.asarray(y['idx']).reshape(-1,3);assert np.array_equal(f0,f1);T0=P0[i][F[i]];T1=P1[i][F[i]]
 d0=np.array([np.linalg.norm(v-closest_triangle(v,T0))for v in v0]);d1=np.array([np.linalg.norm(v-closest_triangle(v,T1))for v in v1]);area=np.linalg.norm(np.cross(v1[f1][:,1]-v1[f1][:,0],v1[f1][:,2]-v1[f1][:,0]),axis=1)/2;assert d1.max()<=max(.005,d0.max()+1e-5) and area.min()>1e-12
 s0=len(exact(v0,f0,np.ones(len(f0),bool)));s1=len(exact(v1,f1,np.ones(len(f1),bool)));decorations.append({'node':n,'parent':names[i],'priorMaxDistance':float(d0.max()),'candidateMaxDistance':float(d1.max()),'priorSelf':s0,'candidateSelf':s1,'candidateMinArea':float(area.min())});print('attached',n,names[i],d0.max(),d1.max(),s0,s1,flush=True)
# Check the changed exported nonphysical pen/outline pieces separately against
# real garments and each actual posed head. Their intersections with the
# parent shell and other strands are intentionally outside this sub-gate.
def merged(g):
 parts=[g.sample(r['node'],0)for r in decorations];vv=np.concatenate([np.asarray(q['pos'],float)for q in parts]);off=np.cumsum([0]+[len(q['pos'])for q in parts]);ff=np.concatenate([np.asarray(q['idx'],int).reshape(-1,3)+off[j]for j,q in enumerate(parts)]);return vv,ff

def cross_pairs(v,f,q,g):
 choose=np.r_[np.ones(len(f),bool),np.zeros(len(g),bool)];r=exact(np.concatenate([v,q]),np.concatenate([f,g+len(v)]),choose);return {(int(i),int(j-len(f)))for i,j in r if i<len(f)<=j}
clothV=np.concatenate(P1[73:86]);co=np.cumsum([0]+[len(v)for v in P1[73:86]]);clothF=np.concatenate([F[i]+co[i-73]for i in range(73,86)]);ov,of=merged(U);nv,nf=merged(W);old_deco_cloth=len(cross_pairs(ov,of,clothV,clothF));new_deco_cloth=len(cross_pairs(nv,nf,clothV,clothF));assert new_deco_cloth==0;deco_pose_report={}
for label,w in poses:
 _,ph,fh,_=mesh(a.candidate_glb,'semantic_063_head',0,w);oldq=cross_pairs(ov,of,ph,fh);newq=cross_pairs(nv,nf,ph,fh);deco_pose_report[label]={'old':len(oldq),'new':len(newq),'added':len(newq-oldq),'removed':len(oldq-newq)};print('derived head',label,deco_pose_report[label],flush=True);assert newq==oldq
print('derived pieces vs real clothing',old_deco_cloth,new_deco_cloth,'head poses',deco_pose_report,flush=True)
receipt=geometry_receipt([dict(name=n,positions=v.reshape(-1).tolist(),indices=f.reshape(-1).tolist())for n,v,f in [('HEAD',P1[86],F[86])]+list(zip(names[:73],P1[:73],F[:73]))]);assert receipt['sha256']=='cd91fcce3a76d62546f8b1e700f6aa710fba4285048ed279c9296abcf8b9f2cc'
out={'asset_sha256':hashlib.sha256(W.raw).hexdigest(),'asset_bytes':len(W.raw),'prior_asset_sha256':hashlib.sha256(U.raw).hexdigest(),'attrs_total':attr_count,'changed':changed,'animation_exact':True,'head_and_garment_same':True,'garment_TRS_max_roundoff_H':world_nearest,'actual_geometry_receipt':receipt,'selected_before':len(p0),'selected_after':len(p1),'old_cloth':len(cloth(p0)),'new_cloth':len(cloth(p1)),'sibling_before':len(sib(p0)),'sibling_after':len(sib(p1)),'sibling_bands_before':b0,'sibling_bands_after':b1,'new_pair_ids':sorted(added),'removed_pair_ids':sorted(removed),'quality':quality,'poses':pose_report,'actual_decorations':decorations,'decoration_cloth_before':old_deco_cloth,'decoration_cloth_after':new_deco_cloth,'decoration_head_poses':deco_pose_report,'scope':'neutral physical full selected assembly; nine actual static facial poses; no dynamic cloth/hair simulation; remaining free transition sibling crossings explicitly retained; all other attachment/dynamics not proven'}
a.out.write_text(json.dumps(out,indent=2));print('PASS',out['asset_sha256'],len(changed),len(p0),len(p1),flush=True)
