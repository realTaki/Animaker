"""Read actual standard GLB, prove fixed old geometry/shape keys unchanged,
new COLOR_0 and conformal jaw ink only, and measure the actual tube against
the head surface for each existing declared GLB expression combination.
The decorative stroke deliberately contacts the skin; do not claim
surface-wide nonintersection or apply this local result to unseen poses."""
import argparse,sys,json,hashlib,numpy as np
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('prior',type=Path);p.add_argument('candidate',type=Path);p.add_argument('actual_audit',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'base/qa'))
from topology_gate import GLB
from geometry_receipt import geometry_receipt
from strict_crossing_gate import mesh,exact
old,new=GLB(a.prior),GLB(a.candidate);head='semantic_063_head'
def attrs(g):
 R={};D=g.doc
 for n in D['nodes']:
  if 'mesh' not in n:continue
  p=D['meshes'][n['mesh']]['primitives'][0]
  for k,i in p['attributes'].items():R[(n['name'],k)]=g.values(i)
  if 'indices' in p:R[(n['name'],'indices')]=g.values(p['indices'])
  for j,t in enumerate(p.get('targets',[])):
   for k,i in t.items():R[(n['name'],j,k)]=g.values(i)
 return R
A,B=attrs(old),attrs(new);changed=[k for k in A if A[k]!=B.get(k)];added=[k for k in B if k not in A]
assert changed==[(head,'COLOR_0')],'Old physical or shape-key streams unexpectedly changed'
n=[z['name'] for z in new.doc['nodes'] if z.get('extras',{}).get('semanticName')=='fixed mandibular surface rim' and 'mesh' in z];assert len(n)==1;n=n[0]
assert set(added)=={(n,k) for k in ['POSITION','NORMAL','TEXCOORD_0','indices']}
C0=np.array(A[(head,'COLOR_0')],dtype='<f4');C=np.array(B[(head,'COLOR_0')],dtype='<f4');digest=hashlib.sha256(C.tobytes()).hexdigest();J=new.sample(n,0);v=np.array(J['pos']);f=np.array(J['idx']).reshape(-1,3)
assert v.shape==(791,3) and len(f)==1344 and np.isfinite(v).all();tube=v.reshape(113,7,3)
assert np.array_equal(tube[:,0],tube[:,-1]);center=tube[:,:6].mean(1);points=np.vstack([center,(center[1:]+center[:-1])/2])
area=np.linalg.norm(np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]),axis=1)*.5;selfpairs=exact(v,f,np.ones(len(f),bool));assert area.min()>1e-12 and not len(selfpairs)
def nearest(P,F,queries):
 T=P[F];a=T[:,0];u=T[:,1]-a;v=T[:,2]-a;uv=(u*v).sum(1);uu=(u*u).sum(1);vv=(v*v).sum(1);den=uu*vv-uv*uv;N=np.cross(u,v);nn=(N*N).sum(1)
 def edge(Q,A,B):
  d=B-A;t=np.sum((Q-A)*d,axis=1)/np.maximum((d*d).sum(1),1e-24);e=Q-(A+np.clip(t,0,1)[:,None]*d);return (e*e).sum(1)
 ret=[]
 for Q in queries:
  w=Q-a;D=(w*N).sum(1);wu=(w*u).sum(1);wv=(w*v).sum(1);x=(wu*vv-wv*uv)/np.maximum(den,1e-24);y=(wv*uu-wu*uv)/np.maximum(den,1e-24);valid=(x>=0)&(y>=0)&(x+y<=1)&(den>1e-24);face=np.where(valid,D*D/np.maximum(nn,1e-24),np.inf)
  d=np.minimum.reduce([face,edge(Q,a,T[:,1]),edge(Q,T[:,1],T[:,2]),edge(Q,T[:,2],a)]);ret.append(np.sqrt(d.min()))
 return np.asarray(ret)
poses={'neutral':{},'blinkHalf':{'blinkHalf':1},'blinkNear':{'blinkNear':1},'mouthSmall':{'mouthSmall':1},'mouthWide':{'mouthWide':1},'blinkMix':{'blinkHalf':.5,'blinkNear':.5},'blinkPartial':{'blinkHalf':.5},'mouthMix':{'mouthSmall':.5,'mouthWide':.5},'blinkMouth':{'blinkNear':.5,'mouthWide':.5}}
report={}
for name,w in poses.items():
 sha,V,F,_=mesh(a.candidate,head,0,w);D=nearest(V,F,points);report[name]=dict(max_centerline_H=float(D.max()),mean_centerline_H=float(D.mean()),samples=len(D),over_0025=int(np.count_nonzero(D>.0025)),weights=w);print(name,report[name],flush=True)
# These audited arrays are independently matched against real GLB by
# check-observed-portable. Test all new stroke/physical hair or garment
# pairing, not all layer-to-layer or arbitrary cloth dynamics.
ha=json.loads((a.actual_audit/'mesh-audit-input.json').read_text());cl=json.loads((a.actual_audit/'garment-geometry.json').read_text())
V=[v];F=[f];off=len(v);I=[-1]*len(f)
for i,(u,F0) in enumerate(zip(ha['P']+[x['P'] for x in cl],ha['F']+[x['F'] for x in cl])):
 x=np.array(u);t=np.array(F0);V.append(x);F.append(t+off);off+=len(x);I.extend([i]*len(t))
F=np.concatenate(F);I=np.array(I);pairs=exact(np.concatenate(V),F,I<0);cross=pairs[(I[pairs[:,0]]>=0)|(I[pairs[:,1]]>=0)]
result={'assetSha256':sha,'old_keys':len(A),'new_keys':len(B),'changed_old_attributes':changed,'new_stroke_attributes':added,'color_rows_changed':int(np.count_nonzero(np.any(C!=C0,axis=1))),'head_color_digest':digest,'stroke':n,'stroke_geometry_receipt':geometry_receipt([dict(name='HEAD',positions=v.reshape(-1).tolist(),indices=f.reshape(-1).tolist())]),'real_vertices':len(v),'triangles':len(f),'minimum_area':float(area.min()),'strict_self':len(selfpairs),'strict_hair_garment':len(cross),'poses':report}
a.out.write_text(json.dumps(result,indent=2));print({k:result[k] for k in ['old_keys','new_keys','color_rows_changed','head_color_digest','stroke_geometry_receipt','strict_hair_garment']});assert not len(cross) and all(q['over_0025']==0 for q in report.values())
