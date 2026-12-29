"""Curvature/arc-length-driven sampling of actual native source-shaped Hermite profiles.
No candidate mesh or held scoring. All geometry evaluated is inherited exact shape interpolation.
"""
from profile import *
import time
T=time.monotonic()
# Union of exact native angular stations, plus each interval midpoint, includes actual radial event corners.
native=np.unique(np.r_[bu,hu]);mids=np.mod((native+np.r_[native[1:],native[0]+1])/2,1);support=np.unique(np.r_[native,mids]);assert len(native)==88
# Exact original long-arm sample must match current continuous profile at its actual 32 station coordinates.
G=json.load(open(L/'candidate-freeze.json'));Q=PosedGLB(L/'candidate-neck-bridge.glb');p=next(x.points for x in Q.parts()if x.name=='neck.local-bridge.old-carrier/0');assert np.max(abs(profile(np.asarray(G['normalizedMiddlePolar']),.6)[0]-p[16:48]))<1e-7
# Predeclare actual global longitudinal criteria, body source radial support and held untouched.
lMax=.003;errMax=.00015;turnMax=12.;minGap=.00035
def interval(a,b):
 t=np.linspace(a,b,9);p,v=profile(support,t,True);u=unit(v);arc=np.linalg.norm(np.diff(p,axis=0),axis=-1).sum(0);ang=np.degrees(np.arccos(np.clip(np.sum(u[1:]*u[:-1],axis=-1),-1,1))).sum(0);ch=p[0][None]+((t-a)/(b-a))[:,None,None]*(p[-1]-p[0])[None];err=np.linalg.norm(p-ch,axis=-1)
 return {'a':a,'b':b,'axialGapMinMm':float(np.min(p[-1,:,1]-p[0,:,1])*1000),'maxArcMm':float(arc.max()*1000),'maxChordErrorMm':float(err.max()*1000),'maxCumulativeTangentTurnDeg':float(ang.max()),'qualified':bool(arc.max()<=lMax and err.max()<=errMax and ang.max()<=turnMax)}
def adapt(a,b):
 r=interval(a,b)
 if r['qualified']:return [r]
 assert r['axialGapMinMm']*.001/2>=minGap,('not qualified within min axial gap',r)
 m=(a+b)/2;return adapt(a,m)+adapt(m,b)
rows=adapt(0,1);ts=np.array([rows[0]['a']]+[r['b']for r in rows]);assert np.all(np.diff(ts)>0)
# Per-ring angular shape approximation: near rim native roster; add deterministic actual angular event or midpoint only where local chord error >0.15 mm.
# Start closest native source roster, never remove the closest native endpoints; preserve exact ring phase at both seams.
def angular(t):
 if t==0:return bu.copy(),0
 if t==1:return hu.copy(),0
 base=bu if t<=.5 else hu;u=np.array(base)
 truth=profile(support,t)[0]
 # Cross-section point distances from actual candidate chord in same angular segment (Euclidean, no hidden source).
 def errors(u):
  P=profile(u,t)[0];ss=np.where(support<u[0],support+1,support);U=np.r_[u,u[0]+1];i=np.clip(np.searchsorted(U,ss,side='right')-1,0,len(u)-1);k=(i+1)%len(u);a=P[i];b=P[k];v=b-a;l=np.clip(np.sum((truth-a)*v,axis=1)/np.sum(v*v,axis=1),0,1);return np.linalg.norm(truth-(a+l[:,None]*v),axis=1)
 for k in range(len(support)):
  e=errors(u);i=int(e.argmax())
  if e[i]<=errMax:break
  assert not np.any(np.isclose(u,support[i],atol=1e-10,rtol=0));u=np.sort(np.r_[u,support[i]])
 else:raise AssertionError('angular profile error cannot qualify')
 return u,float(e.max()*1000)
ring=[];errors=[]
for t in ts:
 u,e=angular(float(t));ring.append(u);errors.append(e)
# No candidate geometry emitted; station data are mathematical profile design, not scored vertices.
receipt={'oldNativeSHA256':sha(SRC),'longNativeSHA256':sha(L/'candidate-neck-bridge.glb'),'longPreflightSHA256':sha(L/'topology-preflight.json'),'longDesignSHA256':sha(L/'candidate-freeze.json'),'actualOldMiddleProfileReplayMaxM':float(np.max(abs(profile(np.asarray(G['normalizedMiddlePolar']),.6)[0]-p[16:48]))),'longitudinalDesignLimits':{'maxArcMm':3,'maxChordErrorMm':.15,'maxTangentTurnDeg':12,'minAxialGapMm':.35},'angularDesignLimitMm':.15,'actualNativeAngularSupportCount':len(native),'actualAngularProfileSupportCount':len(support),'sampledT':ts.tolist(),'ringCounts':list(map(len,ring)),'actualAngularChordErrorMaxMm':errors,'longitudinalIntervals':rows,'candidateT':int(sum(len(x)+len(y)for x,y in zip(ring[:-1],ring[1:]))),'plannedWholeT':int(51630-72-92+sum(len(x)+len(y)for x,y in zip(ring[:-1],ring[1:]))),'actualCommonSourceProfileMinRadiusMm':float(np.linalg.norm((profile(support,np.linspace(0,1,81))[:,:,[0,2]]-O),axis=-1).min()*1000),'scope':'The actual long profile function is unchanged. Source-only native rim shape/tangent/arc observations; no mesh fit or held evaluation. Adaptive angular chord errors computed using only inherited profile on native root angle union plus midpoints. Planned candidate triangle count not a geometry result.','elapsedSeconds':time.monotonic()-T,'ringAngleStations':[u.tolist()for u in ring]}
(D/'sampling-prefit.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps({k:v for k,v in receipt.items()if k!='ringAngleStations'},indent=2))
