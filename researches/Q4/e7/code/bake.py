"""One bounded actual native source key fit only. Held poses are not sampled by this module."""
import argparse,time
from native import *
def main():
 p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--target',required=True);a=p.parse_args()
 out=D/'candidate';assert not out.exists() and not (D/'evaluation').exists()
 t0=time.monotonic();sj,sb,sh=glb(a.source,P['source']['glbSHA256']);tj,tb,th=glb(a.target,P['target']['glbSHA256']);assert len(sj['animations'])==29 and len(tj['animations'])==12
 S=Scene(sj,sb);W=Scene(tj,tb);sbm=bind(sj,sb);tbm=bind(tj,tb);tt,sch=anim(sj,sb,P['source']['motion']);assert len(tt)==85 and len(sch)==53
 A={};different=[]
 for (i,p),vs in sch.items():
  name=sj['nodes'][i]['name'];k=W.nm[name];sparent=sj['nodes'][S.pa[i]]['name'];tparent=tj['nodes'][W.pa[k]]['name'];assert sparent==tparent and np.array_equal(sbm[name],tbm[name]) and np.array_equal(sbm[sparent],tbm[tparent])
  assert np.array_equal(np.linalg.inv(sbm[sparent])@sbm[name],np.linalg.inv(tbm[tparent])@tbm[name])
  if not np.array_equal(S.local[i],W.local[k]):different.append(name)
  A[k,p]=vs.copy()
 root=W.nm['root'];assert np.array_equal(sbm['root'],tbm['root']);parent0=W.world()[W.pa[root]]
 A[root,'translation']=np.asarray([W.local[root,:3,3]+np.linalg.solve(parent0[:3,:3],np.array([0.,0.,V*min(float(t),T)])) for t in tt],np.float32)
 assert len(A)==54
 B={k:v.copy() for k,v in A.items()}
 foot={side:W.foot(side) for side in 'lr'}
 targets={};lengths={}
 for side,(i,f,others) in foot.items():
  k=P['fixedMaterialContact'][side]['anchorNativeKey'];assert float(tt[k])==P['fixedMaterialContact'][side]['actualAnchorTime']
  ma=W.world(A,k=k);P0=W.deform(ma,i);x=P0[W.mesh(i)['I'][f]].mean(0);x[1]=0.
  _,_,step=phase(side,tt[k]);targets[side]=(x,step)
  n=[W.nm[f'{name}_{side}'] for name in ('thigh','calf','foot')];lengths[side]=norm(np.diff(np.asarray([tbm[tj['nodes'][u]['name']][:3,3] for u in n]),axis=0))
  # Local actual chain lengths agree with true bind within original float precision.
  assert np.max(abs(lengths[side]-[norm(W.local[u,:3,3])for u in n[1:]]))<1e-7
 rows=[]
 for k,t in enumerate(tt):
  ma=W.world(A,k=k);r0={'index':k,'t':float(t),'sides':{}}
  for side,(i,f,others) in foot.items():
   q,u,step=phase(side,t);w=weight(u);rr={'q':q,'u':u,'step':step,'influence':w};r0['sides'][side]=rr
   if w==0:continue
   hips,knee,ank=[W.nm[f'{name}_{side}'] for name in ('thigh','calf','foot')];H,K,F=ma[[hips,knee,ank],:3,3];L1,L2=lengths[side]
   p=W.deform(ma,i)[W.mesh(i)['I'][f]].mean(0);x,s0=targets[side];target=x+np.array([0.,0.,(step-s0)*V*T]);delta=w*(target-p);z=norm(delta);cap=z>.025
   if cap:delta*=.025/z
   goal=F+delta;D0=goal-H;dist=norm(D0);along=unit(D0);span=float(np.clip(dist,max(.06,abs(L1-L2)+1e-8),.9985*(L1+L2)));old=unit(F-H);pole=(K-H)-old*np.dot(K-H,old);outward=unit(pole-along*np.dot(pole,along));cos=float(np.clip((L1*L1+span*span-L2*L2)/(2*L1*span),-1,1))
   K2=H+along*L1*cos+outward*L1*math.sqrt(max(0,1-cos*cos));F2=H+along*span
   R1=swing(K-H,K2-H)@ma[hips,:3,:3];R2=swing(F-K,F2-K2)@ma[knee,:3,:3];R3=ma[ank,:3,:3]
   rots=[ma[W.pa[hips],:3,:3].T@R1,R1.T@R2,R2.T@R3]
   for node,mat in zip([hips,knee,ank],rots):
    v=R.from_matrix(mat).as_quat()
    if np.dot(v,A[node,'rotation'][k])<0:v=-v
    B[node,'rotation'][k]=v.astype(np.float32)
   rr.update(requestedCorrectionMetres=float(z),appliedCorrectionMetres=float(norm(delta)),cap=bool(cap),spanUnreachableMetres=float(abs(span-dist)),clampedReach=bool(abs(span-dist)>1e-7))
  mb=W.world(B,k=k)
  for side,(i,f,_) in foot.items():
   r=r0['sides'][side]
   if r['influence']==0:continue
   pa=W.deform(ma,i)[W.mesh(i)['I'][f]].mean(0);pb=W.deform(mb,i)[W.mesh(i)['I'][f]].mean(0);x,s0=targets[side];target=x+np.array([0.,0.,(r['step']-s0)*V*T])
   # Actual key anchor for audit only, not objective feedback.
   r.update(keyErrorABMetres=[float(norm(pa-target)),float(norm(pb-target))])
  rows.append(r0)
 out.mkdir();app=Append(tj,tb);ti,ai=app.action('Q4e7_A_RestAxis_Walk',tt,A);shared={k:v for k,v in ai.items() if np.array_equal(A[k],B[k])};assert set(A)==set(B) and set(A)-set(shared)<={(W.nm[f'{n}_{side}'],'rotation') for n in ('thigh','calf','foot') for side in 'lr'}
 app.action('Q4e7_B_BoundedContact_Walk',tt,B,(ti,shared));app.save(out/'retarget.glb')
 cj,cb,ch=glb(out/'retarget.glb');assert original_exact(tj,tb,cj,cb)
 for name,x in [('Q4e7_A_RestAxis_Walk',A),('Q4e7_B_BoundedContact_Walk',B)]:
  t,chs=anim(cj,cb,name);assert np.array_equal(tt,t) and all(np.array_equal(v,chs[k]) for k,v in x.items())
 result=dict(scope='Frozen native keys only, no held midpoint/other centroid scoring',sourceSHA256=sh,targetSHA256=th,candidateSHA256=ch,animatedCommonJointNames=len({k[0]for k in sch}),differentDefaultPoseNames=sorted(set(different)),actualBindAxesExact=True,sourceRootOwnership='in-place native, common appended travel',nativeTimes=len(tt),sharedChannels=len(shared),changedChannels=[tj['nodes'][k[0]]['name'] for k in A if k not in shared],originalAssetExact=True,boneLengthsMetres={k:v.tolist() for k,v in lengths.items()},rows=rows,seconds=time.monotonic()-t0)
 write(out/'bake-receipt.json',result)
 print('BAKE',ch,'actual modified',result['changedChannels'],'seconds',result['seconds'],flush=True)
if __name__=='__main__':main()
