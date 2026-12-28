"""Decoded actual GLB comprehensive fixed-weight physical motion gate, plus
historical competent A+ structural-core comparison. No projected proxy."""
from pathlib import Path
import os,sys,json,hashlib
import numpy as np
D=Path(__file__).parent;ROOT=Path(os.environ.get('E13_REPO','/home/ubuntu/animaker-migration62/consolidated-role-worktree'));sys.path.insert(0,str(ROOT/'base/qa'))
from strict_crossing_gate import exact
from glb_io import GLB
from anatomy import boundary,vol
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):Path(p).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def states():
 a={'neutral':np.zeros(4)}
 for name,i,j in [('blink',0,1),('mouth',2,3)]:
  for seg in [0,1]:
   for w in [.25,.5,.75,1]:
    q=np.zeros(4)
    if seg==0:q[i]=w
    else:q[i]=1-w;q[j]=w
    a[f'{name}_{seg}_{w:g}']=q
 a['combinedNearWide']=np.array([0,1,0,1.])
 return a
def audit_one(p,f,label,base,pairs0=None,frontmask=None):
 tri=p[f];cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);area=np.linalg.norm(cross,axis=1)/2
 changed=np.any(p[f]!=base[f],axis=(1,2))
 if pairs0 is None:crossed=set(map(tuple,exact(p,f,np.ones(len(f),bool)).tolist()))
 else:
  old={k for k in pairs0 if not changed[k[0]] and not changed[k[1]]}
  new=set(map(tuple,exact(p,f,changed).tolist())) if changed.any() else set()
  crossed=old|new
 groups={}
 for u,v in crossed:
  s=' / '.join(sorted([label[u],label[v]]));groups[s]=groups.get(s,0)+1
 row={'strictPairs':len(crossed),'byComponent':groups,'newPairsVsNeutral':0 if pairs0 is None else len(crossed-pairs0),'degenerate':int((area<1e-14).sum()),'minAreaH2':float(area.min()),'frontProjectedFlip':int((cross[frontmask,2]<=0).sum()) if frontmask is not None else None}
 return row,crossed
def B_study():
 z=np.load(D/'B-anatomy.npz');g=GLB(D/'B-modular-bare.glb');spec=json.loads((D/'B-parts.json').read_text())['parts'];P=z['P'].astype(float);f=np.vstack([z[x['name']]for x in spec]);labels=np.concatenate([np.full(len(z[x['name']]),x['name'],dtype=object)for x in spec]);fm=np.isin(labels,['face_main','orbital_skin','lid_wall_R','lid_wall_L','mouth_surface'])
 defs=[]
 for x in spec:
  name=x['name'];n0=name if not name.startswith('globe_') else name.rsplit('_',1)[0];i=next(i for i,n in enumerate(g.j['nodes'])if n.get('name')==n0);j=1 if name.startswith('globe_') and name.endswith('_back')else 0;pr=g.j['meshes'][g.j['nodes'][i]['mesh']]['primitives'][j]
  ids=np.unique(z[name]);pp=g.arr(pr['attributes']['POSITION']).astype(float);ix=g.arr(pr['indices']).reshape(-1,3);assert np.array_equal(pp,P[ids]) and np.array_equal(ids[ix],z[name]);t=np.array([g.arr(y['POSITION']).astype(float)for y in pr.get('targets',[])]) if 'targets' in pr else np.zeros((4,len(ids),3))
  defs.append((name,ids,pp,t))
 def pose(q):
  arr=P.copy();used=np.zeros(len(P),bool);seamErr=0.
  for n,ids,p,d in defs:
   v=p+np.einsum('i,ivc->vc',q,d);prior=used[ids]
   if prior.any():seamErr=max(seamErr,float(np.max(np.abs(arr[ids[prior]]-v[prior]))))
   arr[ids]=v;used[ids]=True
  assert seamErr<1e-12
  return arr,seamErr
 rows={};b,p0=pose(np.zeros(4));c0=None
 for n,q in states().items():
  p,seam=pose(q);r,c=audit_one(p,f,labels,b,c0,fm)
  if c0 is None:c0=c
  r['weights']=q.tolist();r['actualSharedVertexMaxGapH']=seam;r['semanticMouthRimHeightWidthH']=[float(np.ptp(p[z['mouth'],1])),float(np.ptp(p[z['mouth'],0]))]
  # Actual eye aperture projected AREA in own canonical shape plane,
  # not visible pixels or artistic target.
  r['apertureXYAreasH2']=[float(abs(np.dot(p[z[k],0],np.roll(p[z[k],1],-1))-np.dot(p[z[k],1],np.roll(p[z[k],0],-1)))/2)for k in ['eyeR','eyeL']]
  rows[n]=r;print('B',n,r['strictPairs'],'flip',r['frontProjectedFlip'],'deg',r['degenerate'],flush=True)
 # actual closed independent globes and cavity/skin boundary, teeth topology.
 globes={}
 for s in ['R','L']:
  g0=np.vstack([z[f'globe_{s}_front'],z[f'globe_{s}_back']]);bad,loops=boundary(g0);globes[s]={'T':len(g0),'V':len(np.unique(g0)),'boundary':len(loops),'bad':len(bad),'signedVolumeH3':vol(P,g0)}
 bad,loops=boundary(z['carrier'])
 return {'sha':sha(D/'B-modular-bare.glb'),'actualTriangles':len(f),'actualWeldedCoordinateVertices':len(np.unique(np.vstack([P[np.unique(z[x['name']])]for x in spec]),axis=0)),'actualPhysicalCarrierBoundaryLoops':list(map(len,loops)),'wrongOrNonmanifoldEdges':len(bad),'actualGlobes':globes,'states':rows}
def A_study():
 g=GLB(D/'Aplus.glb');nodes=[64,7,20,247,248,249,250,251];V=[];FF=[];lab=[];Ds=[];base=0
 for i in nodes:
  pr=g.prim(i);p=g.world(i);d=[]
  for k in range(4):d.append(g.world(i,g.arr(pr['attributes']['POSITION']).astype(float)+g.arr(pr['targets'][k]['POSITION']).astype(float))-p)
  v=g.faces(i);V.append(p);FF.append(v+base);lab.extend([g.j['nodes'][i]['name']]*len(v));base+=len(p);Ds.append(np.asarray(d))
 V=np.vstack(V);D0=np.concatenate(Ds,axis=1);F=np.vstack(FF);label=np.asarray(lab,object)
 P,first,inv=np.unique(V,axis=0,return_index=True,return_inverse=True);f=inv[F];d=D0[:,first];rows={};c0=None
 for n,q in states().items():
  raw=V+np.einsum('i,ivc->vc',q,D0);p=P+np.einsum('i,ivc->vc',q,d);gap=float(np.max(np.linalg.norm(raw-p[inv],axis=1)))
  r,c=audit_one(p,f,label,P,c0)
  if c0 is None:c0=c
  r['actualSharedCoordinateMaxGapH']=gap;r['weights']=q.tolist();rows[n]=r;print('A+',n,r['strictPairs'],'deg',r['degenerate'],flush=True)
 return {'sha':sha(D/'Aplus.glb'),'actualPhysicalCoreTriangles':len(F),'actualWeldedVertices':len(P),'scope':'Actual head, two closed scleral globes and new real oral modules; old cosmetic ink/highlights/outline/hair/clothes separately excluded from structural core, not full scene zero contact.', 'states':rows}
if __name__=='__main__':
 which=sys.argv[1] if len(sys.argv)>1 else 'B'
 if which=='B':save(D/'B-decoded-physical.json',B_study())
 else:save(D/'Aplus-decoded-physical.json',A_study())
