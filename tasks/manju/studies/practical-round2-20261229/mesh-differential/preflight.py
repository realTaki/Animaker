"""Actual native V5 topology, exact liner support and conservative local ear clearance.
No held source or new full candidate. Existing previous source-only affine goals frozen.
"""
import sys,json,hashlib,time
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
D=Path(__file__).parent;B=D.parent;S=B/'prior-assisted';sys.path.insert(0,str(S));import anatomical_fit as prev
from posed_glb import PosedGLB
from strict_crossing_gate import cross_exact
A=prev.A;sha=prev.sha;T0=time.monotonic();fit=json.loads((S/'fit.json').read_text());x=np.array(fit['actualFitParams']);pqa=json.loads((B/'candidate-v5-qa.json').read_text());roster={n:(node,pr)for node,j,n,pr in A.surfaces()};raw={n:{k:A.array(v)for k,v in pr['attributes'].items()} for n,(a,pr)in roster.items()}
sk='new-head.craniofacial-skin/0';R=raw[sk]['POSITION'];I=A.array(roster[sk][1]['indices']).reshape(-1,3);P,idx,ii=np.unique(R,axis=0,return_index=True,return_inverse=True);ii=ii.reshape(-1);F=ii[I];assert len(F)==1904;assert np.array_equal(P[ii],R)
T=[A.array(t['POSITION']) for t in roster[sk][1]['targets']];tp=np.stack([R]+[R+v for v in T]);assert np.max(abs(tp[:,idx][:,ii]-tp))<=1e-7
n=len(P);E=defaultdict(list)
for f,t in enumerate(F):
 for a,b in zip(t,np.roll(t,-1)):E[tuple(sorted((int(a),int(b))))].append(f)
assert all(len(v)<=2 for v in E.values());edges=np.array(list(E));L=np.linalg.norm(P[edges[:,0]]-P[edges[:,1]],axis=1);assert (L>1e-9).all();G=coo_matrix((np.r_[L,L],(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=(n,n)).tocsr();boundary={i for k,v in E.items()if len(v)==1 for i in k};tree=cKDTree(P);groups={};rimmap={};poses={}
for side in ('R','L'):
 k='eye.'+side;on='new-head.eye-optical-'+side+'/0';ray=raw[on]['POSITION'][:24];d,ix=tree.query(ray);assert max(d)<1e-7 and len(set(ix))==24 and set(ix)<=boundary;groups[k]=np.sort(ix);rimmap[k]=ix.tolist()
 # Actual source V5 physical optic/rim target endpoints agree exactly, pose deltas too.
 op=[A.array(t['POSITION']) for t in roster[on][1]['targets']];o=np.stack([ray]+[(raw[on]['POSITION']+v)[:24]for v in op]);err=np.max(abs(o-tp[:,idx[ix]]));assert err<2e-7,err;poses[k]=float(err)
 k='ear.'+side;en='new-head.ear.'+side+'/0';records=[v for v in pqa['restCrossings']['head×head']if v['A']==sk and v['B']==en];assert len(records)==1 and records[0]['count']==49;fids=np.unique(np.array(records[0]['pairs'])[:,0]);groups[k]=np.unique(F[fids])
allv=np.concatenate(list(groups.values()));assert len(np.unique(allv))==len(allv),{k:len(v)for k,v in groups.items()}
# The fixed physical neck rim is non-ocular boundary (actual28). Source oral center, central nasal support and crown exact.
neck=np.array(sorted(boundary-set(groups['eye.L'])-set(groups['eye.R'])));assert len(neck)==28,len(neck)
protect=np.zeros(n,bool);protect[neck]=True;protect|=(P[:,1]<1.381)|((np.abs(P[:,0])<.017)&(P[:,1]<1.414)&(P[:,2]>.070))|(P[:,1]>1.54)
# Exact brow root support in native front xy host; only visible near skin. Original brows preserved. Record qualifying nearest projected skin triangles.
tri=R[I];xy=tri[:,:,:2];E2=xy[:,1]-xy[:,0];F2=xy[:,2]-xy[:,0];den=E2[:,0]*F2[:,1]-E2[:,1]*F2[:,0]
def supports(v,tol=1e-7):
 a=v[:2]-xy[:,0];u=np.divide(a[:,0]*F2[:,1]-a[:,1]*F2[:,0],den,out=np.full(len(den),-1e9),where=abs(den)>1e-13);w=np.divide(E2[:,0]*a[:,1]-E2[:,1]*a[:,0],den,out=np.full(len(den),-1e9),where=abs(den)>1e-13);b=np.c_[1-u-w,u,w];hit=np.flatnonzero((b>=-tol).all(1)&(b<=1+tol).all(1));z=(b[hit]*tri[hit,:,2]).sum(1);return hit,b[hit],z
browRec={}
for side in ('R','L'):
 name='new-head.brow.'+side+'/0';v=raw[name]['POSITION'];owned=[]
 for q in v:
  h,b,z=supports(q,1e-5)
  if not len(h):continue
  k=int(np.argmin(abs(z-q[2])))
  if abs(z[k]-q[2])<=.004:owned.append(int(h[k]))
 if owned:
  p=np.unique(F[owned]);protect[p]=True
 browRec[side]={'actualBrowVertices':len(v),'qualifiedProjectedHostCount':len(owned),'protectedSkinFaces':sorted(set(owned)),'sourceRestZToleranceM':.004}
# True liner supports from original V5 rest and all actual six native morph endpoints (the original F6 source host offset is .48mm).
liner={};linerRec={}
for side in ('R','L'):
 name='new-head.upper-eyeliner-'+side+'/0';v=raw[name]['POSITION'];T=[A.array(t['POSITION'])for t in roster[name][1]['targets']];old=np.stack([v]+[v+t for t in T]);parents=[];bary=[];errors=[];amb=0
 for j,q in enumerate(v):
  h,ba,z=supports(q,2e-5);ok=abs(z-(q[2]-.00048))<=2e-6;h,ba=h[ok],ba[ok];assert len(h)>0,(side,j)
  pred=np.einsum('ki,mkij->mkj',ba,tp[:,I[h]],optimize=True);pred[:,:,2]+=.00048;er=np.amax(abs(pred-old[:,j,None,:]),axis=(0,2));good=np.flatnonzero(er<=2e-6);assert len(good),(side,j,er.min())
  if len(good)>1:amb+=1
  k=int(good[np.lexsort((h[good],er[good]))[0]]);parents.append(int(h[k]));bary.append(ba[k]);errors.append(float(er[k]))
 liner[side]=(np.array(parents),np.array(bary));linerRec[side]={'nativeLinerRows':len(v),'actualMaxRestAndSixMorphEndpointSupportErrorM':max(errors),'multipleCoincidentQualifiedSupportRows':amb}
# Fixed support based on real metric graph; no source mask or hidden source interior.
dists={k:dijkstra(G,directed=False,indices=v,min_only=True)for k,v in groups.items()};radius={k:.075 if k.startswith('eye')else.065 for k in groups};outside=np.min(np.stack([v/radius[k]for k,v in dists.items()]),axis=0)>1.
fixed=protect|outside;collides=[k for k,v in groups.items()if fixed[v].any()];assert not collides,collides
for vv in groups.values():fixed[vv]=True
free=np.flatnonzero(~fixed);assert len(free)>=50
# Conservative prior-goal local ear path bound, actual independent physical meshes at rest.
parts={q.name:q for q in A.parts()};hp=[]
for name,q in parts.items():
 if not name.startswith('new-hair.'):continue
 node,pr=roster[name];m=np.array(A.doc['meshes'][A.doc['nodes'][node]['mesh']]['extras']['physicalVertexMap'],int);V=np.zeros((m.max()+1,3));V[m]=q.points;hp.append((name,V,m[q.triangles]))
contact={};limits={}
for side in ('R','L'):
 en='new-head.ear.'+side+'/0';q=parts[en];ep,eii=np.unique(q.points,axis=0,return_inverse=True);ef=eii.reshape(-1)[q.triangles];goal=prev.affine('ear.'+side,ep,x)-ep
 def pairs(p):
  out={}
  for n,v,f in hp:
   if np.any(p.max(0)<v.min(0))or np.any(v.max(0)<p.min(0)):continue
   r=cross_exact(p,ef,v,f)
   if len(r):out[n]=len(r)
  return out
 base=pairs(ep);maxv=0.;rows=[];stop=False
 for v in np.linspace(0,1,21):
  z=pairs(ep+v*goal);ok=set(z)<=set(base)and sum(z.values())<=sum(base.values());rows.append({'amplitude':float(v),'strictByHair':z,'qualified':bool(ok)})
  if not ok:stop=True;break
  maxv=float(v)
 limits['ear.'+side]=maxv;contact[side]={'baselinePairs':base,'prefix':rows,'maxConsecutiveQualifiedAmplitude':maxv,'sourceGoalAbstained':maxv<.10}
for k in ('eye.R','eye.L'):limits[k]=1.
rec={'inputV5SHA256':sha(B/'candidate-v5.glb'),'analyticalCandidateSHA256':sha(S/'candidate-prior-assisted.glb'),'previousSourceFitSHA256':sha(S/'fit.json'),'sourceObservationSHA256':sha(S/'observations.json'),'skinActualRawV':len(R),'skinPhysicalV':len(P),'skinActualT':len(F),'actualNeckBoundaryCount':len(neck),'actualRimSharedRestAndSixMorphErrorM':poses,'actualAnchorGroups':{k:v.tolist()for k,v in groups.items()},'actualNativeFixedCount':int(fixed.sum()),'actualNativeFreeCount':len(free),'physicalGeodesicSupportM':radius,'browSupport':browRec,'linerSupportReadback':linerRec,'earClearancePrefix':contact,'controlAmplitudeUpperBounds':limits,'elapsedSeconds':time.monotonic()-T0,'scope':'No held source read or new full candidate; exact original geometry qualification, source-only prior affine goals, physical ear context rest feasibility only. Nonlinear skin/hair/pose gate later.'}
np.savez_compressed(D/'preflight-private.npz',P=P,F=F,ii=ii,idx=idx,fixed=fixed,free=free,neck=neck,edges=edges,**{k.replace('.','_'):v for k,v in groups.items()},**{f'liner_parent_{k}':p for k,(p,b)in liner.items()},**{f'liner_bary_{k}':b for k,(p,b)in liner.items()})
rec['privatePreflightSHA256']=sha(D/'preflight-private.npz');(D/'preflight.json').write_text(json.dumps(rec,indent=2)+'\n');print(json.dumps({k:v for k,v in rec.items()if k not in('actualAnchorGroups','browSupport')},indent=2))
