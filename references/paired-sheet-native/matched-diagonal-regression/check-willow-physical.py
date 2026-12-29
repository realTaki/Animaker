"""Independent read-only actual Willow role own topology and native candidate. No render/fit."""
from pathlib import Path
from collections import Counter
import sys,json,hashlib,numpy as np,time
repo,role,private,replay,out=map(Path,sys.argv[1:]);sys.path.insert(0,str(repo/'base/qa'));from strict_crossing_gate import exact;from posed_glb import PosedGLB
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();r=json.load(open(replay));assert r['all33OldDefaultExact'] and r['all33V2MatchedExact'] and r['all33V3MatchedExact'];assert sha(private)==r['privateEqualUDefaultGeometrySHA']
read=lambda n:json.load(open(role/n));hist=read('matched-diagonal-check.json');assert sha(role/'matched-diagonal-check.json')==r['sourceHashes']['matched-diagonal-check.json']
files={k:role/('new-hair-meshes-'+k+'.json')for k in ['v2','v2-matched-diagnostic','v3']};files['v2-equal-u-default-diagnostic']=private
res={};T=time.monotonic()
def topo(P,F,name):
 assert np.isfinite(P).all();assert F.min()>=0 and F.max()<len(P);area=np.linalg.norm(np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]),axis=1);assert (area>0).all()
 pairs=exact(P,F,np.ones(len(F),bool));edges=Counter((min(a,b),max(a,b))for tri in F for a,b in zip(tri,np.roll(tri,-1)));direct=Counter((a,b)for tri in F for a,b in zip(tri,np.roll(tri,-1)));v6=np.einsum('ij,ij->i',P[F[:,0]],np.cross(P[F[:,1]],P[F[:,2]])).sum()
 return dict(name=name,triangles=len(F),self_pairs=len(pairs),nonmanifold_edges=sum(c!=2 for c in edges.values()),bad_winding_edges=sum(1 for a,b in edges if direct[a,b]!=1 or direct[b,a]!=1),signed_volume=float(v6/6),euler=len(P)-len(edges)+len(F))
for k,p in files.items():
 if k in hist:assert sha(p)==hist[k]['source_sha256']==r['sourceHashes'][p.name]
 data=json.load(open(p));rows=[topo(np.asarray(m['positions'],dtype='f4').astype(float),np.asarray(m['indices'],int),m['name'])for m in data]
 rec={'sourceSHA':sha(p),'mesh_count':len(rows),'triangles':sum(x['triangles']for x in rows),'self_pairs':sum(x['self_pairs']for x in rows),'nonmanifold_edges':sum(x['nonmanifold_edges']for x in rows),'bad_winding_edges':sum(x['bad_winding_edges']for x in rows),'nonpositive_volume_count':sum(x['signed_volume']<=0 for x in rows),'euler2_count':sum(x['euler']==2 for x in rows),'rows':rows}
 if k in hist:
  old=hist[k];assert all(rec[z]==old[z]for z in rec if z!='sourceSHA'),k
 res[k]=rec;print(k,{z:v for z,v in rec.items()if z!='rows'},flush=True)
assert res['v2']['triangles']==res['v2-equal-u-default-diagnostic']['triangles']==res['v2-matched-diagnostic']['triangles']==11808
assert res['v2']['self_pairs']==87 and res['v2-matched-diagnostic']['self_pairs']==res['v3']['self_pairs']==0
G=role/'willow-r2-v3.glb';assert sha(G)=='ca6abc5f821db0f68e2261af8af6cb5aa58e4eb11151455ece9674c24231c397';m=PosedGLB(G);p3=json.load(open(files['v3']));lookup={s['name']:s for s in m.doc['meshes']};posed={p.name:p for p in m.parts()};native=[]
for q in p3:
 name='Willow hair v2 | '+q['name'];z=lookup[name]['primitives'][0];P=np.asarray(q['positions'],'f4');F=np.asarray(q['indices'],int);A=m.array(z['attributes']['POSITION']);I=m.array(z['indices']).reshape(-1,3);J=m.array(z['attributes']['JOINTS_0']);W=m.array(z['attributes']['WEIGHTS_0']);assert np.array_equal(A,P)and np.array_equal(I,F);assert (J[:,0]==4).all()and (J[:,1:]==0).all() and (W[:,0]==1).all()and (W[:,1:]==0).all()
 p=posed[name+'/0'];t=topo(p.points.astype(float),p.triangles.astype(int),q['name']);assert t['self_pairs']==0 and t['nonmanifold_edges']==0 and t['bad_winding_edges']==0 and t['signed_volume']>0 and t['euler']==2
 native.append({'name':q['name'],'rawNativeP_IExact':True,'nativeHeadJointOnly':True,'nativeRestTopology':t})
assert len(native)==33;total=sum(len(p.triangles)for p in posed.values());assert total==58796
contact={}
for f in ['v3-contacts.json','v3-pose1-contacts.json']:
 q=read(f);assert q['model_sha256']==sha(G) and q['hair_count']==33 and q['hair_triangles']==11276
 contact[f]={'sourceSHA':sha(role/f),'pose':q['pose'],'clip':q['clip'],'time':q['time'],**{k:v for k,v in q.items()if k.startswith('strict_') and isinstance(v,int)}}
assert all(c['strict_self_pairs']==c['strict_hair_head_pairs']==c['strict_hair_eyes_mouth_pairs']==c['strict_hair_other_host_pairs']==0 for c in contact.values())
receipt={'scope':'Actual strict own topology re-evaluated on recorded Float32 P/I for all 33 leaves; historical three role arms independently exact per-lock. Additional equal-u legacy triangulation diagnostic from exact same v2 matched P and sample roster, no role fit/score replacement. Actual existing v3 native raw P/I and evaluated rest topology read directly. Whole role hair-hair/head/body/eye pose-contact numbers quoted from exact prior role receipts, not independently re-evaluated context. No new role, no rerender, no art/physical whole-head pass.','replaySHA':sha(replay),'strictGateSHA':sha(repo/'base/qa/strict_crossing_gate.py'),'arms':res,'nativeV3':{'sourceSHA':sha(G),'all33RawNativeP_IExact':True,'hairT':11276,'wholeT':total,'activeParts':len(posed),'headOnlySkin':True,'rows':native},'originalRoleContactReceipts':contact,'elapsedSeconds':time.monotonic()-T}
out.write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n');print('native v3 all33 P/I + rest topology exact, whole',total,'active parts',len(posed),'prior context contacts',contact,flush=True)
