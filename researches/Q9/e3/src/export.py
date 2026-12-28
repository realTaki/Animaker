"""Existing edgeSheet output mapped onto exact real role panel attributes.
No hand-edited vertices, skin, UV, texture or unrelated geometry changes."""
from pathlib import Path
import os,hashlib,json,sys
import numpy as np
from glb_io import GLB
from prepare import ROLE,gridmap
D=Path(__file__).parent;R=Path(os.environ['E3_REPO'])
sys.path.insert(0,str(R/'base/qa'))
from strict_crossing_gate import exact
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def norm(a):return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-20)
def stats(a):return np.percentile(a,[0,50,95,100]).tolist()
def mesh_report(v,f):
 u,inv=np.unique(v,axis=0,return_inverse=True);f0=inv[f];edges=np.sort(np.vstack([f0[:,[0,1]],f0[:,[1,2]],f0[:,[2,0]]]),axis=1);e,c=np.unique(edges,axis=0,return_counts=True)
 area=np.linalg.norm(np.cross(u[f0[:,1]]-u[f0[:,0]],u[f0[:,2]]-u[f0[:,0]]),axis=1)/2
 volume=float(np.einsum('ij,ij->i',u[f0[:,0]],np.cross(u[f0[:,1]],u[f0[:,2]])).sum()/6)
 directed=np.vstack([f0[:,[0,1]],f0[:,[1,2]],f0[:,[2,0]]]);order=np.sign(directed[:,1]-directed[:,0]);key,inv2=np.unique(np.sort(directed,axis=1),axis=0,return_inverse=True);s=np.bincount(inv2,weights=order)
 # canonical Float64 strict: raw duplicate rim vertices mapped to true
 # exact coordinates first, avoiding shared geometric-edge false positives.
 contacts=exact(u.astype(float),f0.astype(int),np.ones(len(f0),bool))
 return {'rawV':len(v),'weldedV':len(u),'triangles':len(f),'edges':len(e),'Euler':len(u)-len(e)+len(f),'boundary':int((c==1).sum()),'nonmanifold':int((c>2).sum()),'windingBad2Edge':int(((c==2)&(s!=0)).sum()),'degenerate':int((area<1e-14).sum()),'minAreaM2':float(area.min()),'signedVolumeM3':volume,'strictSelfPairs':len(contacts)}
def near(p,q):
 d=q[1:]-q[:-1];a=q[:-1];t=np.clip(np.einsum('nsi,si->ns',p[:,None]-a,d)/np.sum(d*d,axis=1),0,1);v=a[None]+t[:,:,None]*d[None];return np.linalg.norm(p[:,None]-v,axis=-1).min(1)
guide=json.loads((D/'guides.json').read_text());out={}
for role,r in ROLE.items():
 g=GLB(r['file']);i=r['node'];nu,nv=r['nu'],r['nv'];m,rim,rm,ix,T=gridmap(g,r);P=g.arr(g.prim(i)['attributes']['POSITION']).astype(float);N0=g.arr(g.prim(i)['attributes']['NORMAL']).astype(float);F=g.faces(i);sF=F[:T];V=len(P);base=P[m].reshape(2,nv+1,nu+1,3);oldF=np.searchsorted(ix,sF)
 assert np.array_equal(ix[oldF],sF)
 out[role]={'A':{'baselineSHA':sha(r['file']),'panelReport':mesh_report(P[ix],oldF),'panelTriangleCount':int(T),'panelRawVertices':len(ix),'roleSourceControlLowerBound':guide[role]['sourceControlCount'],'inheritedGuideCoordinates':2*(nv+1)*3}}
 for arm in ['B','C']:
  h=GLB(r['file']);pr=h.prim(i);data=json.loads((D/f'{role}-{arm}-edge-native.json').read_text());v=np.asarray(data['vertices']);Q=np.asarray(data['faces'],int);t0=np.vstack([Q[:,[0,1,2]],Q[:,[0,2,3]]]);direct=mesh_report(v,t0)
  # input is inner then outer, top to hem; existing native grid front
  # outer then inner, hem to top. Preserve original exact indices.
  z=v.reshape(2,nv+1,nu+1,3)[::-1,::-1]
  p=P.copy();p[m]=z.reshape(-1,3);p[rim]=p[rm]
  # normal recompute in actual original raw-index domain, separate rim
  # normals as before. No external normal field faking surface shape.
  n=N0.copy();acc=np.zeros_like(P);tr=p[sF];nn=np.cross(tr[:,1]-tr[:,0],tr[:,2]-tr[:,0])
  for k in range(3):np.add.at(acc,sF[:,k],nn)
  n[ix]=norm(acc[ix])
  pr['attributes']['POSITION']=h.add(p,'VEC3',34962);pr['attributes']['NORMAL']=h.add(n,'VEC3',34962)
  h.write(D/f'{role}-{arm}.glb');a=GLB(D/f'{role}-{arm}.glb');pp=a.arr(a.prim(i)['attributes']['POSITION']).astype(float);na=a.arr(a.prim(i)['attributes']['NORMAL'])
  assert a.b[:g.old]==g.b and a.j['nodes']==g.j['nodes'] and a.j['skins']==g.j['skins'] and a.j['animations']==g.j['animations'] and a.j['materials']==g.j['materials'] and np.array_equal(a.faces(i),F)
  old=g.prim(i);new=a.prim(i);assert all(new['attributes'][k]==u for k,u in old['attributes'].items() if k not in ['POSITION','NORMAL'])
  other=np.setdiff1d(np.arange(len(P)),ix);assert np.array_equal(pp[other],P[other]);assert np.array_equal(na[other],N0[other])
  # Actual exported physical guides, not ideal input.
  nz=pp[m].reshape(2,nv+1,nu+1,3);delta=np.linalg.norm(nz-base,axis=-1)
  borders={}
  for label,g0,g1 in [('innerLeft',base[1,:,0],nz[1,:,0]),('innerRight',base[1,:,-1],nz[1,:,-1]),('outerHem',base[0,0,:],nz[0,0,:]),('outerTop',base[0,-1,:],nz[0,-1,:]),('outerLeft',base[0,:,0],nz[0,:,0]),('outerRight',base[0,:,-1],nz[0,:,-1])]:
   borders[label]={'indexShiftMm':stats(np.linalg.norm(g0-g1,axis=1)*1000),'bidirectionalCurveGapMm':stats(np.r_[near(g0,g1),near(g1,g0)]*1000)}
  # Physical normals at same indexed triangles; this is geometric
  # comparison, not a guarantee all old faces' orientations desirable.
  t=P[sF];nold=norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]));newt=pp[sF];nnew=norm(np.cross(newt[:,1]-newt[:,0],newt[:,2]-newt[:,0]));dot=np.sum(nold*nnew,axis=1)
  caps=guide[role]['avoid'];minGap=1e6
  for c in caps:
   a0=np.asarray(c['a']);dd=np.asarray(c['b'])-a0;t=np.clip((v[:data['innerCount']]-a0)@dd/np.sum(dd*dd),0,1);gap=np.linalg.norm(v[:data['innerCount']]-(a0+t[:,None]*dd),axis=1)-c['r'];minGap=min(minGap,gap.min())
  out[role][arm]={'glbSHA':sha(D/f'{role}-{arm}.glb'),'nativeEdgeSheetReport':direct,'decodedPanelReport':mesh_report(pp[ix],oldF),'unchangedOtherPanelRows':int(len(other)),'allOriginalBinAndNonPNExact':True,'truePanelPositionShiftMm':stats(delta.ravel()*1000),'borderMetrics':borders,'oldNewNormalDotP0P50P95P100':stats(dot),'oldNewNormalsNegativeCount':int((dot<0).sum()),'innerVertexCapsuleMinGapMm':float(minGap*1000),'inheritedGuideCoordinates':2*(nv+1)*3,'incrementalHandSetNumericValues':0,'genericSuppliedOutwardSign':guide[role]['outward'],'folds':0 if arm=='B' else 3}
  print(role,arm,out[role][arm]['decodedPanelReport'],'caps min',round(minGap*1000,3),'hem gap',borders['outerHem']['bidirectionalCurveGapMm'],flush=True)
(D/'build-receipt.json').write_text(json.dumps(out,indent=2)+'\n')
