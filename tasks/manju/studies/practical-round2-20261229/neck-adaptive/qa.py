"""Actual old/candidate native P/I/skin and local neck closure/crossings across 13 original clip states.
Retained source triangles same native geometry by construction; new bridge context assessed directly.
"""
from pathlib import Path
import sys,json,time,hashlib
from collections import defaultdict
import numpy as np
D=Path(__file__).parent;R=Path(__import__('os').path.expandvars('${ANIMAKE_REPO}'));sys.path.insert(0,str(R/'base/qa'));from posed_glb import PosedGLB,join,Part
from strict_crossing_gate import exact,cross_exact
T=time.monotonic();sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest();src=Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_CUFF_WORK}/candidate.glb'));candidate=D/'candidate-neck-bridge.glb';A=PosedGLB(src);C=PosedGLB(candidate);freeze=json.loads((D/'candidate-freeze.json').read_text());assert sha(candidate)==freeze['candidateSHA256'];z=np.load(D/'topology-preflight-private.npz');HR='head/0';BR='skin.shared-body-field/0';NR='neck.local-bridge.old-carrier/0';hi=np.array(freeze['headCycleRawIDs']);bi=np.array(freeze['bodyCycleRawIDs']);counts=freeze['ringCounts'];nb,nh=counts[0],counts[-1];nhi=sum(counts[:-1]);offset=np.asarray(freeze['ringOffsets']);keep=z['keep'];removed=z['remove'];cap=z['bodyCap']
def roster(m):return {n:(a,j,p)for a,j,n,p in m.surfaces()}
a,b=roster(A),roster(C);assert set(b)-set(a)=={NR};assert C.doc['skins']==A.doc['skins'] and C.doc['animations']==A.doc['animations'] and C.file.bin[:len(A.file.bin)]==A.file.bin
assert C.doc['nodes'][:len(A.doc['nodes'])]==A.doc['nodes'];assert C.doc['materials'][:len(A.doc['materials'])]==A.doc['materials'];
for n in a:
 pa=a[n][2];pb=b[n][2];assert pa.get('targets')==pb.get('targets')and pa['material']==pb['material']
 if n==HR:
  assert {k:v for k,v in pa['attributes'].items()if k!='NORMAL'}=={k:v for k,v in pb['attributes'].items()if k!='NORMAL'};oldN=A.array(pa['attributes']['NORMAL']);newN=C.array(pb['attributes']['NORMAL']);changes=np.flatnonzero(np.any(oldN!=newN,axis=1));assert np.array_equal(changes,np.asarray(freeze['changedHeadNormalRawIDs']));h0=A.array(pa['attributes']['POSITION']);assert set(map(tuple,h0[changes]))<=set(map(tuple,h0[hi]))
 else:assert pa['attributes']==pb['attributes']
 if n not in(HR,BR):assert pa==pb
 elif n==HR:assert np.array_equal(C.array(pb['indices']).reshape(-1,3),A.array(pa['indices']).reshape(-1,3)[keep])
 else:assert np.array_equal(C.array(pb['indices']).reshape(-1,3),np.delete(A.array(pa['indices']).reshape(-1,3),cap,axis=0))
# Exact native raw boundary positions, weights, and stored normals; only bridge has new color/UV.
for k in ('POSITION','NORMAL','JOINTS_0','WEIGHTS_0'):
 nh0=C.array(b[HR][2]['attributes'][k])[hi];nb0=A.array(a[BR][2]['attributes'][k])[bi];n0=C.array(b[NR][2]['attributes'][k]);assert np.array_equal(nh0,n0[nhi:])and np.array_equal(nb0,n0[:nb]),k

def used(p):
 idx,ii=np.unique(p.triangles,return_inverse=True);return Part(p.name,p.points[idx],ii.reshape(p.triangles.shape),p.two_sided)

def weld(ps):
 ps=[used(p)for p in ps];P,F,_=join(ps);Q,ii=np.unique(P,axis=0,return_inverse=True);F=ii.reshape(-1)[F];tri=Q[F];ar=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1);E=defaultdict(list)
 for j,t in enumerate(F):
  for a,b in zip(t,np.roll(t,-1)):E[tuple(sorted((int(a),int(b))))].append((int(a),int(b)))
 bd=[v[0]for v in E.values()if len(v)==1];nx={u:v for u,v in bd};loops=[];left=set(nx)
 if len(nx)==len(bd) and set(nx)==set(nx.values()):
  while left:
   u=min(left);l=[u];v=nx[u]
   while v!=u:l.append(v);v=nx[v];assert len(l)<=len(left)
   left-=set(l);loops.append(len(l))
 strict=exact(Q,F,np.ones(len(F),bool));return {'physicalActiveV':len(Q),'T':len(F),'boundary':len(bd),'boundaryLoops':sorted(loops),'sameDirection':sum(len(v)==2 and v[0]==v[1]for v in E.values()),'nonmanifold':sum(len(v)>2 for v in E.values()),'degenerate':int((ar<1e-12).sum()),'Euler':len(Q)-len(E)+len(F),'strict':len(strict),'strictPairs':strict.tolist()}

def pair(A,F,B,G):
 if not len(F)or not len(G):return np.empty((0,2),int)
 p=A[F];q=B[G]
 if np.any(p.max((0,1))<q.min((0,1)))or np.any(q.max((0,1))<p.min((0,1))):return np.empty((0,2),int)
 return cross_exact(A,F,B,G)
# Actual ordered seam edge face selection from original raw indices by native same rest physical position. These true incident triangles fixed across pose.
h0=A.array(a[HR][2]['attributes']['POSITION']);b0=A.array(a[BR][2]['attributes']['POSITION']);_,hii=np.unique(h0,axis=0,return_inverse=True);hii=hii.reshape(-1);hF=C.array(b[HR][2]['indices']).reshape(-1,3);bF=C.array(b[BR][2]['indices']).reshape(-1,3);nF=C.array(b[NR][2]['indices']).reshape(-1,3)
def edge_faces(f,i,j):return np.flatnonzero(np.any((f==i)&(np.roll(f,-1,axis=1)==j),axis=1)|np.any((f==j)&(np.roll(f,-1,axis=1)==i),axis=1))
def match(host,ring,ft,rstart):
 out=[]
 for i,u in enumerate(ring):
  v=ring[(i+1)%len(ring)];a0=edge_faces(host,int(u),int(v));b0=edge_faces(ft,rstart+i,rstart+(i+1)%len(ring));assert len(a0)==len(b0)==1;out.append((int(a0[0]),int(b0[0])))
 return np.asarray(out)
hE=match(hii[hF],hii[hi],nF,nhi);bE=match(bF,bi,nF,0)
def normals(p,f):
 q=p[f];u=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]);area=np.linalg.norm(u,axis=1);return u/np.maximum(area[:,None],1e-30),area

def seam(h,b,n):
 hn,_=normals(h.points,h.triangles);bn,_=normals(b.points,b.triangles);nn,area=normals(n.points,n.triangles);angles={}
 for k,N,e in [('head',hn,hE),('body',bn,bE)]:
  a=np.degrees(np.arccos(np.clip((N[e[:,0]]*nn[e[:,1]]).sum(1),-1,1)));angles[k]={'count':len(a),'p50Deg':float(np.median(a)),'p95Deg':float(np.quantile(a,.95)),'maxDeg':float(a.max()),'above30':int((a>30).sum()),'above65':int((a>65).sum()),'actualPerEdgeDeg':a.tolist()}
 t=n.points[n.triangles];L=((np.roll(t,-1,axis=1)-t)**2).sum((1,2));qual=2*np.sqrt(3)*area/L;angles['bridgeActualTriangleQuality']={'min':float(qual.min()),'p05':float(np.quantile(qual,.05)),'median':float(np.median(qual)),'minDoubleArea':float(area.min()),'belowPoint025':int((qual<.025).sum()),'belowPoint05':int((qual<.05).sum()),'below1eMinus8Area':int((area<1e-8).sum())}
 E=defaultdict(list)
 for j,f0 in enumerate(n.triangles):
  for a0,b0 in zip(f0,np.roll(f0,-1)):E[tuple(sorted((int(a0),int(b0))))].append(j)
 rid=np.searchsorted(offset,np.arange(len(n.points)),side='right')-1;groups={'circumferential':[],'longitudinalOrDiagonal':[]}
 for e,v in E.items():
  if len(v)!=2:continue
  turn=float(np.degrees(np.arccos(np.clip(nn[v[0]]@nn[v[1]],-1,1))));tag='circumferential' if rid[e[0]]==rid[e[1]] else 'longitudinalOrDiagonal';groups[tag].append([int(e[0]),int(e[1]),int(v[0]),int(v[1]),turn])
 for tag,v in groups.items():
  f=np.asarray(v);a=f[:,-1];angles[tag]={'count':len(a),'p50Deg':float(np.quantile(a,.5)),'p95Deg':float(np.quantile(a,.95)),'maxDeg':float(a.max()),'above30':int((a>30).sum()),'above65':int((a>65).sum()),'actualEdgeTriangleTurnRows':v}
 return angles

states=[];clips=[(None,0)]+[(x['name'],float(t))for x in A.doc['animations']for t in(.25,.5,.75)];assert len(clips)==13
for clip,time0 in clips:
 x={p.name:p for p in A.parts(clip=clip,time=time0)};y={p.name:p for p in C.parts(clip=clip,time=time0)};assert set(y)-set(x)=={NR};assert all(np.array_equal(x[k].points,y[k].points)for k in x);assert all(np.array_equal(x[k].triangles,y[k].triangles)for k in x if k not in(HR,BR));n=y[NR];h=y[HR];b0=y[BR];err=max(float(np.max(abs(n.points[:nb]-b0.points[bi]))),float(np.max(abs(n.points[nhi:]-h.points[hi]))));allgeo=join(list(y.values()));PP,FF,_=allgeo;area=np.linalg.norm(np.cross(PP[FF][:,1]-PP[FF][:,0],PP[FF][:,2]-PP[FF][:,0]),axis=1)
 oldHB=pair(x[HR].points,x[HR].triangles,x[BR].points,x[BR].triangles);newHB=pair(h.points,h.triangles,b0.points,b0.triangles);nh=pair(n.points,n.triangles,h.points,h.triangles);nbq=pair(n.points,n.triangles,b0.points,b0.triangles);w=weld([h,b0,n]);nself=exact(n.points,n.triangles,np.ones(len(n.triangles),bool));
 # Actual loss/new context restricted to changed faces, unchanged original native triangles cannot create new IDs. Logical neck region compares same untouched name separately.
 context=[]
 for name,p in x.items():
  if name in(HR,BR):continue
  q0=pair(x[HR].points,x[HR].triangles[removed],p.points,p.triangles);q1=pair(x[BR].points,x[BR].triangles[cap],p.points,p.triangles);q2=pair(n.points,n.triangles,p.points,p.triangles)
  if len(q0)+len(q1)+len(q2):context.append({'untouchedPart':name,'removedHeadOldStrict':len(q0),'removedBodyCapOldStrict':len(q1),'newBridgeStrict':len(q2),'oldHeadFacePairs':[[int(removed[u]),int(v)]for u,v in q0],'oldBodyCapFacePairs':[[int(cap[u]),int(v)]for u,v in q1],'newBridgeFacePairs':q2.tolist()})
 oldsum=sum(v['removedHeadOldStrict']+v['removedBodyCapOldStrict']for v in context);newsum=sum(v['newBridgeStrict']for v in context);newNames=[v['untouchedPart']for v in context if v['newBridgeStrict']>0 and v['removedHeadOldStrict']+v['removedBodyCapOldStrict']==0]
 r={'clip':clip,'time':time0,'actualUnchangedNativeParts':len(x)-2,'maxSharedSeamNativePosePositionErrorM':err,'nativeAllFinite':bool(np.isfinite(PP).all()),'nativeNearZeroDoubleArea':int((area<1e-12).sum()),'priorHeadBodyCrossPairs':len(oldHB),'retainedHeadBodyCrossPairs':len(newHB),'bridgeHeadCrossPairs':len(nh),'bridgeBodyCrossPairs':len(nbq),'bridgeSelfStrict':len(nself),'physicalUnionSkinOldAperturesRemain':w,'actualSeamGeometry':seam(h,b0,n),'localRemovedVsNewContext':context,'priorLocalNeckContextCrossings':oldsum,'candidateBridgeContextCrossings':newsum,'newLocalContextNamedParts':newNames,'priorHeadBodyCrossTriangleIDs':oldHB.tolist(),'retainedHeadBodyCrossTriangleIDs':newHB.tolist(),'newBridgeHeadCrossTriangleIDs':nh.tolist(),'newBridgeBodyCrossTriangleIDs':nbq.tolist()};states.append(r);print(clip,time0,'seam',err,'old/new union',len(oldHB),w['strict'],'new head/body',len(nh),len(nbq),'context',oldsum,newsum,newNames,'angles',r['actualSeamGeometry']['head']['p95Deg'],r['actualSeamGeometry']['body']['p95Deg'],flush=True)
# No whole eye closure: selected anatomical skin retains original true 36+36+24 old physical boundaries. Directed neck seam closes, not optical adaptation.
physical={'all13NativeStatesFiniteNondegenerate':all(x['nativeAllFinite']and x['nativeNearZeroDoubleArea']==0 for x in states),'all13ExactNativePWSameSharedRim':all(x['maxSharedSeamNativePosePositionErrorM']==0 for x in states),'all13SelectedSkinUnionStrict0':all(x['physicalUnionSkinOldAperturesRemain']['strict']==0 for x in states),'all13NativeNoNeckBoundaryOrWindingDefect':all(x['physicalUnionSkinOldAperturesRemain']['boundaryLoops']==[24,36,36]and x['physicalUnionSkinOldAperturesRemain']['sameDirection']==0 and x['physicalUnionSkinOldAperturesRemain']['nonmanifold']==0 and x['physicalUnionSkinOldAperturesRemain']['degenerate']==0 for x in states),'all13BridgeOwnStrict0':all(x['bridgeSelfStrict']==0 for x in states),'all13LocalContextCountsNonincreaseAndNoNewNamed':all(x['candidateBridgeContextCrossings']<=x['priorLocalNeckContextCrossings']and not x['newLocalContextNamedParts']for x in states),'all13SeamGeometricP95LE30MaxLE65':all(x['actualSeamGeometry'][k]['p95Deg']<=30and x['actualSeamGeometry'][k]['maxDeg']<=65 for x in states for k in('head','body')),'all13InternalEveryEdgeFamilyP95LE30MaxLE65':all(x['actualSeamGeometry'][k]['p95Deg']<=30 and x['actualSeamGeometry'][k]['maxDeg']<=65 for x in states for k in('circumferential','longitudinalOrDiagonal')),'all13BridgeMinQualityPoint025Area1eMinus8':all(x['actualSeamGeometry']['bridgeActualTriangleQuality']['min']>=.025 and x['actualSeamGeometry']['bridgeActualTriangleQuality']['minDoubleArea']>=1e-8 for x in states)}
res={'oldNativeSHA256':sha(src),'candidateSHA256':sha(candidate),'actualOriginalNativeParts':len(a),'originalRawAllExistingAttributesExceptSelectedObsoleteCapNExact':True,'originalAllUnchangedP_UV_J_W_MaterialsClipsSkinExact':True,'onlyActiveObsoleteCapNativeNRowsUpdated':len(freeze['changedHeadNormalRawIDs']),'actualOnlyOldLocalHeadAndBodyTriangleRowsRemoved':True,'nativeWholeCandidateActiveT':sum(len(p.triangles)for p in C.parts()),'actualPoseCount':len(states),'actualStates':states,'gates':physical,'elapsedSeconds':time.monotonic()-T,'scope':'Exact actual native old rest + 4 original clip times .25/.5/.75. Old eye+mouth apertures remain (no independent eye closure branch). Local strict noncoplanar contact with unchanged context; original retained P/I same, only local removed region/bridge can change contact. No swept/coplanar/proximity proof. Actual geometric seam angle from true native P/I; stored normals not acceptance.'};(D/'qa.json').write_text(json.dumps(res,indent=2)+'\n');print('QA',physical,res['elapsedSeconds'],flush=True)
