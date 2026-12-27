"""2D actual internal optical contours as uncertain attachment constraints.

Previous outer Face_Eye/Face seam fit is fixed. Use the same independently
built 205V/321T chart, same 12 broad skin controls and fixed training views,
no GT source mesh/depth or held refs until all candidates are frozen.
Actual optical masks (parts4|5) are separate physical layers, not the skin
surface. Model only a forward interval [skinZ, skinZ+attachmentLimit]
in front-view parameterization, no extra shape controls and no assumption
their visible material boundary coincides at zero offset. Include a clearly
labeled zero-offset sensitivity as deliberately stronger assumption.
"""
from pathlib import Path
import json,hashlib,time
import numpy as np
src=Path(__file__).with_name('semantic_curve_fit.py').read_text().split("variants={'curve-prior':zbase}")[0]
exec(src,globals())
# No previous truth/held results accessed. All input from 2D masks, same
# registered rows and observed identities; no material GT depth and no
# generated semantic predictor claimed.
bound=.05*span[0] # prior from projected width, not physical GT
interior_weight=.5
HYP={'skinControlCount':12,'extraAttachmentParameters':0,'offsetLimitPx':bound,
 'offsetLimitDefinition':'0.05 of front visible chart width; fixed from 2D source only',
 'interiorTrackWeight':interior_weight,'nonnegativeOpticalForwardOffset':'observed front optical overlay lies on/forward of hidden skin along original front ray; boundary support uncertain',
 'comparisons':['existing outer-only global12','joint zero-offset sensitivity','joint bounded-offset'],
 'decision':'same held eleven after candidate freeze; real internal improvement requires held visible depth/nearest/coverage gain, not just training edge error'}
# Actual 2D internal edges of union EyeStar/glint visible layers explicitly
# adjacent to Face_Eye skin, not their internal boundaries or brow/face.
def optical_edges(a):
 arr=sem[a];edges=[]
 for y in rowYs:
  l=arr[y];O=(l==4)|(l==5)
  enter=(l[:-1]==2)&O[1:];leave=O[:-1]&(l[1:]==2)
  for x in np.flatnonzero(enter|leave)+1:
   g=group(a,x)
   if g not in (0,1):continue
   edges.append(dict(y=int(y),x=int(x),orientation=1 if enter[x-1]else -1,identity=g,id=len(edges)))
 return edges
sourceO=optical_edges(0);inter=[]
for s in sourceO:
 p=np.array([s['x']-320,s['y']+.5-320]);j=int(tri.find_simplex(p))
 if j<0 or not valid[j]:continue
 T=tri.transform[j];b=T[:2]@(p-T[2]);b=np.r_[b,1-b.sum()]
 ids=lookup[tri.simplices[j]]
 # find matching actual oriented chart face; Delaunay remap orientation
 # and kept source largest group preserve indices.
 hits=np.flatnonzero(np.all(np.sort(F,axis=1)==np.sort(ids),axis=1));assert len(hits)==1
 inter.append({**s,'id':len(inter),'p':p.tolist(),'vid':ids.tolist(),'w':b.tolist(),'tri':int(hits[0])})
targetO={a:optical_edges(a)for a in END}
print('INTERIOR seen source',len(inter),'target',[(a,len(v))for a,v in targetO.items()],flush=True)
IV=np.array([q['vid']for q in inter]);IB=np.array([q['w']for q in inter]);IP=np.array([q['p']for q in inter]);IT=np.array([q['tri']for q in inter])
def internal_visibility(z,a):
 t=np.deg2rad(a);sa=np.sin(t);ca=np.cos(t);P=np.c_[xy,z];q=np.c_[xy[:,0]*ca-z*sa,xy[:,1]];depth=xy[:,0]*sa+z*ca
 sx=(q[IV]*IB[:,:,None]).sum(1);sd=(depth[IV]*IB).sum(1)
 n=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]])
 nz=n@np.array([sa,0.,ca]);facing=nz>thresholds['faceVisibilityNormalCosMin']*np.linalg.norm(n,axis=1)
 A=q[F[:,0]];u=q[F[:,1]]-A;v=q[F[:,2]]-A;den=u[:,0]*v[:,1]-u[:,1]*v[:,0];good=facing&(abs(den)>1e-8)
 A=A[good];u=u[good];v=v[good];den=den[good];T=F[good]
 if not len(T):return sx[:,0]+320,np.full(len(inter),False)
 w=sx[:,None,:]-A[None,:,:];L=(w[:,:,0]*v[None,:,1]-w[:,:,1]*v[None,:,0])/den;M=(u[None,:,0]*w[:,:,1]-u[None,:,1]*w[:,:,0])/den
 inside=(L>=-1e-6)&(M>=-1e-6)&(L+M<=1+1e-6)
 dep=depth[T[:,0]]+L*(depth[T[:,1]]-depth[T[:,0]])+M*(depth[T[:,2]]-depth[T[:,0]])
 db=np.where(inside,dep,-np.inf).max(1);ok=facing[IT]&(sd>=db-thresholds['selfOcclusionDepthTolerancePx'])
 return sx[:,0]+320,ok
def internal_pairs(z,cap):
 rows=[];summ={}
 for a in END:
  xp,visible=internal_visibility(z,a);sa=np.sin(np.deg2rad(a));far=xp-sa*cap;lo1=np.minimum(xp,far);hi1=np.maximum(xp,far)
  S=defaultdict(list);T=defaultdict(list)
  for i,s in enumerate(inter):
   if visible[i]and np.isfinite(centers[a][s['identity'],0]):S[(s['y'],s['orientation'],s['identity'])].append(i)
  for t in targetO[a]:T[(t['y'],t['orientation'],t['identity'])].append(t)
  k0=k1=0
  for key,ii in S.items():
   tt=T.get(key,[])
   if not tt:continue
   xx=np.array([q['x']for q in tt]);d=np.maximum(lo1[ii,None]-xx[None,:],0)+np.maximum(xx[None,:]-hi1[ii,None],0)
   # Tiny tie breaker among zero-distance feasible intervals; identity,
   # epipolar row, orientation and one-to-one already preserve candidates.
   cost=d+1e-5*np.abs(xp[ii,None]-xx)
   ri,cj=linear_sum_assignment(cost)
   for u,v in zip(ri,cj):
    if d[u,v]>thresholds['maxPairDistancePx']:continue
    i=ii[u];t=tt[v];actual=float(t['x']);j=t['id']
    # Constraint on true skin forward coordinate, derived from a 2D
    # projection of unknown stand-off. If target is in interval, inactive;
    # else set skin target to the nearest feasible interval endpoint.
    rawz=(IP[i,0]*np.cos(np.deg2rad(a))-(actual-320))/sa
    observedSkinLo=rawz-cap;observedSkinHi=rawz
    current=float((z[IV[i]]*IB[i]).sum())
    clamped=float(np.clip(current,observedSkinLo,observedSkinHi))
    active=abs(current-clamped)>1e-9
    rows.append(dict(yaw=a,source=i,target=j,targetX=actual,lowDepthPx=float(observedSkinLo),highDepthPx=float(observedSkinHi),active=active,desiredDepthPx=clamped,residual=float(d[u,v]),identity=inter[i]['identity']))
    k0+=1;k1+=int(active)
  summ[a]={'selfVisibleSupport':int(visible.sum()),'targetInternalEdges':len(targetO[a]),'matched':k0,'violationActive':k1}
 return rows,summ
def interior_summary(z,cap):
 rows,v=internal_pairs(z,cap);a=np.array([r['residual']for r in rows])
 return {'rows':len(rows),'active':sum(r['active']for r in rows),'meanIntervalViolationPx':float(a.mean())if len(a)else None,'p95Px':float(np.quantile(a,.95))if len(a)else None,'views':v}
W=broad(4,3);Wsam=(W[V]*B[:,:,None]).sum(1);IW=(W[IV]*IB[:,:,None]).sum(1);RB=reg(4,3)
def solve_joint(cap,name):
 z=zbase.copy();prev=np.zeros(12);history=[]
 initial_outer,initial_ss=associations(z);init_int,_=internal_pairs(z,cap)
 for i in range(thresholds['iterations']):
  out,summary=associations(z);inn,isumm=internal_pairs(z,cap)
  Co=defaultdict(int);Ci=defaultdict(int)
  for r in out:Co[r['source']]+=1
  for r in inn:Ci[r['source']]+=1
  O=[];A=[]
  for r in out:
   j=r['source'];a=np.deg2rad(r['yaw']);base=(zbase[V[j]]*B[j]).sum();t=r['targetX']-320-sample_xy[j,0]*np.cos(a)+base*np.sin(a)
   J=-np.sin(a)*Wsam[j];w=1/Co[j];O.append(dict(jacobian=J[None,:],delta=[t],confidence=w));A.append(J*np.sqrt(w))
  for r in inn:
   if not r['active']:continue
   j=r['source'];a=np.deg2rad(r['yaw']);base=(zbase[IV[j]]*IB[j]).sum()
   # Active interval loss in *pixel projection*, same units as outer
   # actual seam. No exact optic depth, no learnable offset parameters.
   J=-np.sin(a)*IW[j];t=-np.sin(a)*(r['desiredDepthPx']-base);w=interior_weight/Ci[j]
   O.append(dict(jacobian=J[None,:],delta=[t],confidence=w));A.append(J*np.sqrt(w))
  A=np.array(A);sv=np.linalg.svd(A,compute_uv=False)
  cond=float(sv[0]/sv[-1])if len(sv)>=12 and sv[-1]>0 else None
  info={'iter':i,'actualOuterRows':len(out),'actualInternalRows':len(inn),'activeInternal':sum(r['active']for r in inn),'rank':int(np.linalg.matrix_rank(A)),'condition':cond,'weightMass':sum(r['confidence']for r in O)}
  try:d=fit_handle_system(O,lower=np.full(12,-zbase.min()),upper=np.full(12,240-zbase.max()),regularizer=RB,pixel_transition=thresholds['robustTransitionPx'],max_condition=thresholds['maxCondition'])
  except ValueError as e:info['rejected']=str(e);history.append(info);return None,history
  step=.65 if i<4 else .85;ds=(1-step)*prev+step*d;z=zbase+W@ds;info['outerAfter']=describe(z);info['innerAfter']=interior_summary(z,cap);info['maxStepPx']=float(np.max(abs(ds-prev)));history.append(info);prev=ds
  print(name,i,info['condition'],info['outerAfter']['meanAbsPx'],info['innerAfter']['meanIntervalViolationPx'],info['innerAfter']['rows'],flush=True)
  if info['maxStepPx']<.05:break
 if (describe(z)['nRows']<.9*len(initial_outer) or interior_summary(z,cap)['rows']<.9*len(init_int)):
  history.append({'rejected':'lost >10% matched outer/internal support','outer':describe(z),'internal':interior_summary(z,cap)})
  return None,history
 return z,history
# Reuse previous outer-only training-frozen candidate without re-reading
# true GT or comparing its held score before fitting new candidates.
oldf=D/'semantic-curve-prefit-frozen.json';old=json.loads(oldf.read_text());assert old['sourceCameraReceiptSHA']==sha(drp)
assert np.allclose(zbase,np.array(old['candidateZ']['curve-prior']))
variants={'outer-only-global12':np.array(old['candidateZ']['curve-global12'])};solver={};caps={}
for name,cap in [('joint-zero-offset-sensitivity',0.),('joint-bounded-optical-offset',bound)]:
 z,s=solve_joint(cap,name);solver[name]=s
 if z is not None:variants[name]=z;caps[name]=cap
# Same allowance for reporting old and new, even zero-offset sensitivity.
frozen={'hypothesis':HYP,'sourceCameraReceiptSHA':sha(drp),'priorOuterCurvePrefitSHA':sha(oldf),'sourceInternalEdges':inter,'targetInternalEdges':targetO,'candidateZ':{k:z.tolist()for k,z in variants.items()},'outerTraining':{k:describe(z)for k,z in variants.items()},'boundedInternalTraining':{k:interior_summary(z,bound)for k,z in variants.items()},'zeroOffsetInternalTraining':{k:interior_summary(z,0.)for k,z in variants.items()},'solver':solver}
fp=D/'semantic-interior-prefit-frozen.json';fp.write_text(json.dumps(frozen,indent=2));print('prefit',sha(fp),flush=True)
# Actual retained held geometry evaluation only here.
glob={'__file__':str(Path(__file__).with_name('chart_hypothesis.py')),'__name__':'__private_eval__'}
exec(chs.split('for h in [16,8]:')[0],glob);assert np.array_equal(glob['make_chart'](16)[0],xy)
out={}
for name,z in variants.items():
 pp,t,h=glob['glb_roundtrip'](D/('interior-'+name+'.glb'),np.c_[xy,z],F,glob['scale'])
 out[name]={'sha':h,'geometry':glob['topology'](pp,t),'held':glob['eval_patch'](pp,t)}
 print(name,out[name]['held']['summary'],out[name]['held']['visibleGTNearestMm'],flush=True)
report={'scope':'Private HJT oracle categorical RASTER semantic segmentation. Added internal observed optical/skin junctions with fixed 2D forward-offset interval, not true skin-depth targets nor copied source geometry. Same chart topology/12 skin controls, no added parameters, same training/held camera rosters. Ambiguous/hidden rows excluded; this is a conservative but unvalidated prior of the optical boundary attaching near the skin. The zero-offset case is a deliberately stronger sensitivity, not physical truth. No true shape/depth data read until all candidates frozen; real held surrounding source geometry is an evaluation-only occluder. Not whole face or actual RGB estimation.',
 'prefitSHA':sha(fp),'hypothesis':HYP,'solver':solver,'outerTraining':frozen['outerTraining'],'boundedInternalTraining':frozen['boundedInternalTraining'],'zeroOffsetInternalTraining':frozen['zeroOffsetInternalTraining'],'models':out}
rr=D/'private-semantic-interior-results.json';rr.write_text(json.dumps(report,indent=2));print('receipt',sha(rr),flush=True)
