"""Exact actual native Willow thick boot shell qualification / shared source identity."""
from pathlib import Path
import json,hashlib,sys,numpy as np
from glb import GLB,S,SOURCE
D=Path(__file__).parent;R=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(R/'base/qa'));from posed_glb import PosedGLB
SRC=Path(SOURCE['Willow']['path']);EXPECT=SOURCE['Willow']['sha256'];N=52;M=48;W=N+1;K=(M+1)*W;OUTER=N*M*2;NEWN=26;NEWM=24
SIDES={'l':267,'r':304}
def load():
 assert S(SRC)==EXPECT
 return GLB(SRC),PosedGLB(SRC)
def grid_faces(n,m):
 w=n+1;k=np.arange(m)[:,None]*w+np.arange(n)[None,:];return np.stack([np.stack([k,k+1,k+w],axis=-1),np.stack([k+1,k+w+1,k+w],axis=-1)],axis=-2).reshape(-1,3)
def rim_ids(n,m):
 k=(n+1)*(m+1);w=n+1
 lo=np.arange(n,-1,-1);hi=m*w+np.arange(n+1)
 # Raw exported rim vertices are original low/high paired outer/inner copies.
 return np.concatenate([np.stack([lo,lo+k],axis=1).ravel(),np.stack([hi,hi+k],axis=1).ravel()])
def weld_exact(P,F):
 # Source exporter emits true position duplicates; the exact pair checks below
 # distinguish any rounded duplicate from actual raw/source skin seam.
 q,inv=np.unique(np.round(P,7),axis=0,return_inverse=True);ff=inv[F]
 ue,ct=np.unique(np.sort(np.concatenate([ff[:,[0,1]],ff[:,[1,2]],ff[:,[2,0]]]),axis=1),axis=0,return_counts=True)
 # Exact oriented native face halfedges across physical position weld.
 dr=np.concatenate([ff[:,[0,1]],ff[:,[1,2]],ff[:,[2,0]]]);s=np.sort(dr,axis=1);_,ii=np.unique(s,axis=0,return_inverse=True)
 bal=np.bincount(ii,weights=np.sign(dr[:,1]-dr[:,0]),minlength=len(ue))
 return {'physicalV':len(q),'physicalE':len(ue),'physicalT':len(F),'boundaryEdges':int((ct==1).sum()),'nonmanifoldEdges':int((ct>2).sum()),'orientationUnbalancedEdges':int((bal!=0).sum()),'Euler':len(q)-len(ue)+len(F)}
def native_part(g,p,side,pose=None):
 node=SIDES[side];n=g.doc['nodes'][node];pr=g.doc['meshes'][n['mesh']]['primitives'][0];a=pr['attributes'];name='Suede boot '+side+'/0'
 assert set(a)=={'POSITION','NORMAL','WEIGHTS_0','JOINTS_0'} and not pr.get('targets') and g.doc['materials'][pr['material']].get('alphaMode','OPAQUE')=='OPAQUE'
 raw={k:g.array(v)for k,v in a.items()};f=g.array(pr['indices']).astype(int).reshape(-1,3);pos=p.parts(only=[name],**(pose or {}))[0];assert np.array_equal(pos.triangles,f)
 skin=g.doc['skins'][n['skin']];globalW=np.zeros((len(raw['JOINTS_0']),len(skin['joints'])),float);np.add.at(globalW,(np.arange(len(globalW))[:,None],raw['JOINTS_0']),raw['WEIGHTS_0'])
 return {'node':node,'name':name,'mesh':n['mesh'],'primitive':pr,'raw':raw,'F':f,'P':pos.points,'W':globalW,'skin':skin,'actualSourceMaterial':pr['material']}
def exact_source_grid(z):
 P,F,raw=z['P'],z['F'],z['raw'];assert len(P)==2*K+4*W and len(F)==2*OUTER+N*4 and z['primitive']['extras']['outerCount']==OUTER*3
 expected=grid_faces(N,M);assert np.array_equal(F[:OUTER],expected)and np.array_equal(F[OUTER:2*OUTER],expected[:,[0,2,1]]+K)
 r=rim_ids(N,M);rid=np.arange(2*K,len(P));assert len(r)==len(rid)
 assert np.array_equal(raw['POSITION'][r],raw['POSITION'][rid]) and np.array_equal(z['W'][r],z['W'][rid]) and np.array_equal(P[r],P[rid])
 gap=np.linalg.norm(P[:K]-P[K:2*K],axis=1);Wdiff=np.abs(z['W'][:K]-z['W'][K:2*K]).sum(1)
 px=P[:2*K].reshape(2,M+1,W,3);wx=z['W'][:2*K].reshape(2,M+1,W,-1);seamP=float(np.linalg.norm(px[:,:,0]-px[:,:,-1],axis=-1).max());seamW=float(np.abs(wx[:,:,0]-wx[:,:,-1]).sum(-1).max())
 assert seamP==0 and seamW==0
 topo=weld_exact(P,F);assert topo['boundaryEdges']==topo['nonmanifoldEdges']==topo['orientationUnbalancedEdges']==0 and topo['Euler']==0
 # Validate original rim edge pattern: each strip source uses identical triangle
 # connectivity, with possible overall order inferred exactly from actual first cell.
 rem=F[2*OUTER:];patterns=[]
 for j in range(2):
  base=2*K+j*2*W
  normalize=[(rem[j*N*2+i*2:j*N*2+i*2+2]-base-2*i).tolist()for i in range(N)]
  assert all(x==normalize[0]for x in normalize)
  patterns.append(normalize[0])
 return {'nativeRawV':len(P),'nativeT':len(F),'actualOuterT':OUTER,'actualInnerT':OUTER,'actualClosingRimT':len(F)-2*OUTER,'actualGridShape':[M+1,W],'actualNativeRimCopyPositionAndGlobalWExact':True,'actualNativeRimPattern':patterns,'actualOriginalPeriodicSeamPMaxM':seamP,'actualOriginalPeriodicSeamGlobalWeightMaxL1':seamW,'actualPairRestGapMmMinP50P95Max':(np.percentile(gap,[0,50,95,100])*1000).tolist(),'actualPairedWallGlobalWeightL1MinP50P95Max':np.percentile(Wdiff,[0,50,95,100]).tolist(),'actualNativeMaterial':z['actualSourceMaterial'],'actualNativeSkinRoot':z['skin']['skeleton'],'actualNativeAttrs':list(z['raw']),'actualTopology':topo}
