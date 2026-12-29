"""Single prospective periodic low-DOF native contact fit on exact actual 85 source keys.
No held subframes, physical contacts or new view data are acquired by fitter."""
from native import *
from scipy.optimize import least_squares
import time
t0=time.monotonic();Q0=json.loads((D/'qualification.json').read_text());tj,tb,th=glb(P['target']['path'],P['target']['glbSHA256']);aj,ab,ah=glb(D/'A-native.glb',Q0['nativeA_SHA']);assert ab[:len(tb)]==tb
S=Scene(aj,ab);tt,A=anim(aj,ab,'Q4e7_new_A_RestAxis_Walk');assert len(tt)==85 and len(A)==54 and len(tj['animations'])==13
world=np.array([S.world(A,k=k)for k in range(len(tt))]);data=[]
for side in 'lr':
 n=[S.nm[f'{name}_{side}']for name in ('thigh','calf','foot')];H,K,F=world[:,n][:,:,:3,3].transpose(1,0,2);U=K-H;V0=F-K;normal=unit(np.cross(U,V0));e=unit(np.cross(normal,U));assert norm(np.cross(unit(U),unit(V0))).min()>1e-6
 # Actual anchor desired exactly from locked A native material phase.
 z=Q0['actualTargets'][side];i,f,_=S.foot(side);xx=np.array([phase(side,t)[1]for t in tt]);ww=np.array([weight(u)for u in xx]);k=P['fixedMaterialContact'][side]['anchorNativeKey'];at=np.asarray(z['targetAnchorMetres']);_,_,step0=phase(side,tt[k])
 desired=[]
 for i0,t in enumerate(tt):
  _,u,step=phase(side,t);p=S.deform(world[i0],i)[S.mesh(i)['I'][f]].mean(0);target=at+np.array([0,0,(step-step0)*V*T]);desired.append(ww[i0]*(target-p))
 x=np.clip((xx-.18)/.36,0,1);basis=np.c_[(1-x)**3,3*x*(1-x)**2,3*x*x*(1-x),x**3]*ww[:,None]
 data.append(dict(side=side,nodes=n,H=H,K=K,F=F,U=U,V=V0,n=normal,e=e,w=ww,active=ww>0,basis=basis,desired=np.array(desired)))
def forward(z,c):
 angle=z['basis']@c.T;ang=np.radians(angle);rv=ang[:,0,None]*z['n']+ang[:,1,None]*z['e'];Q=R.from_rotvec(rv).as_matrix();nq=np.einsum('nij,nj->ni',Q,z['n']);Fq=R.from_rotvec(nq*ang[:,2,None]).as_matrix();K2=z['H']+np.einsum('nij,nj->ni',Q,z['U']);R2=Fq@Q;F2=K2+np.einsum('nij,nj->ni',R2,z['V'])
 return K2,F2,Q,R2,angle
dt=np.diff(tt.astype(float))
def objective(c):
 c=c.reshape(2,3,4);rows=[]
 for z,cc in zip(data,c):
  K,F,*_=forward(z,cc);a=z['active'];rows.append(((F-z['F']-z['desired'])[a]*1000/np.sqrt(a.sum()*2)).ravel())
  for cor in [K-z['K'],F-z['F']]:
   vel=np.diff(cor,axis=0)/dt[:,None];dj=vel-np.roll(vel,1,axis=0);rows.append((dj*2/np.sqrt(len(dj)*4)).ravel())
 rows.append(c.ravel()*.10/np.sqrt(c.size))
 return np.concatenate(rows)
r0=objective(np.zeros(24));t=time.monotonic();opt=least_squares(objective,np.zeros(24),bounds=(-6.,6.),max_nfev=60,xtol=1e-10,ftol=1e-10,gtol=1e-9);dt0=time.monotonic()-t
r={'scope':'One bounded least_squares, true actual A/source native keys and explicit periodic stance envelope, original material anchor only; fixed root and pelvis. No held data, fit once.','trainNativeKeys':85,'nativeActiveKeysEach':[int(z['active'].sum())for z in data],'actualSolverStatus':int(opt.status),'actualSolverSuccess':bool(opt.success),'actualNfev':int(opt.nfev),'actualNjev':int(opt.njev),'actualOneSolveSeconds':dt0,'actualInitialAggregateObjective':float(norm(r0)),'actualFinalAggregateObjective':float(norm(opt.fun)),'actualCoefficientsDegrees':opt.x.reshape(2,3,4).tolist(),'actualMaxAbsCoefficientDeg':float(abs(opt.x).max()),'actualSolverOptimality':float(opt.optimality)}
if not opt.success:
 write(D/'fit-receipt.json',r);print(r);sys.exit(0)
C={k:v.copy()for k,v in A.items()};sides={}
for z,c in zip(data,opt.x.reshape(2,3,4)):
 K,F,Q,R2,an=forward(z,c);aa=z['active'];hip,calf,ank=z['nodes'];lengths=Q0['actualTargets'][z['side']]['nativeLengthsM'];rr=[]
 for k in range(len(tt)):
  if not aa[k]:continue
  r1=Q[k]@world[k,hip,:3,:3];r2=R2[k]@world[k,calf,:3,:3];r3=world[k,ank,:3,:3]
  loc=[world[k,S.pa[hip],:3,:3].T@r1,r1.T@r2,r2.T@r3]
  for n,mat in zip(z['nodes'],loc):
   q=R.from_matrix(mat).as_quat()
   if q@A[n,'rotation'][k]<0:q=-q
   C[n,'rotation'][k]=q.astype(np.float32)
 for k in range(len(tt)):
  ma=S.world(C,k=k);h,kp,fp=ma[z['nodes'],:3,3]
  a0=world[k,z['nodes'],:3,3];e0=norm(fp-F[k]);e1=norm(kp-K[k]);l=norm(np.diff(ma[z['nodes'],:3,3],axis=0))
  delta=norm(fp-a0[2]);reach=norm(fp-h);bend=angle(kp-h,fp-kp)
  n0=unit(np.cross(a0[1]-a0[0],a0[2]-a0[1]));n1=unit(np.cross(kp-h,fp-kp));kdot=float(n0@n1)
  assert max(e0,e1)<2e-6
  rec={'index':k,'t':float(tt[k]),'influence':float(z['w'][k]),'actualBoneLengthErrorM':float(abs(l-lengths).max()),'actualThighDeltaDeg':rotangle(world[k,hip,:3,:3],ma[hip,:3,:3]),'actualCalfDeltaDeg':rotangle(world[k,calf,:3,:3],ma[calf,:3,:3]),'actualAnkleOrientationDeltaDeg':rotangle(world[k,ank,:3,:3],ma[ank,:3,:3]),'actualBendDeg':bend,'actualKneePlaneDot':kdot,'actualCorrectionMm':float(delta*1000),'actualReachFractionOfTwoLengths':float(reach/sum(lengths)),'actualPredictedDesiredCorrectionResidualMm':float(norm((fp-a0[2])-z['desired'][k])*1000)}
  rr.append(rec)
 act=[x for x in rr if x['influence']>0];core=[x for x in rr if x['influence']>=1-1e-9]
 sides[z['side']]={'actualInitialActiveAnchorCorrectionResidualRMSMm':float(np.sqrt(np.mean(norm(z['desired'][aa])**2))*1000),'actualFinalKeyResidualRMSMm':float(np.sqrt(np.mean([x['actualPredictedDesiredCorrectionResidualMm']**2 for x in act]))),'actualMaxBoneLengthErrorM':max(x['actualBoneLengthErrorM']for x in rr),'actualMaxCoreReachFraction':max(x['actualReachFractionOfTwoLengths'] for x in core),'actualMaxCorrectionMm':max(x['actualCorrectionMm'] for x in act),'actualMinActiveBendDeg':min(x['actualBendDeg']for x in act),'actualMinActiveKneePlaneDot':min(x['actualKneePlaneDot']for x in act),'actualMaxThighDeltaDeg':max(x['actualThighDeltaDeg']for x in rr),'actualMaxCalfDeltaDeg':max(x['actualCalfDeltaDeg']for x in rr),'actualMaxAnkleDeltaDeg':max(x['actualAnkleOrientationDeltaDeg']for x in rr),'rows':rr}
# Exact native selected channels and outside protected.
changed={k for k in A if not np.array_equal(A[k],C[k])};allowed={(S.nm[f'{p}_{s}'],'rotation')for p in ('thigh','calf','foot')for s in 'lr'};assert changed<=allowed and len(changed)>0
for z in data:
 for n in z['nodes']:assert np.array_equal(A[n,'rotation'][~z['active']],C[n,'rotation'][~z['active']])
r['actualKeySideGuards']=sides
r['actualKeyPhysicalGuardsPass']=all(z['actualMaxBoneLengthErrorM']<=1e-6 and z['actualMaxCoreReachFraction']<=.9985 and z['actualMaxCorrectionMm']<=25 and z['actualMinActiveBendDeg']>=2 and z['actualMinActiveKneePlaneDot']>0 and z['actualMaxThighDeltaDeg']<=15 and z['actualMaxCalfDeltaDeg']<=15 and z['actualMaxAnkleDeltaDeg']<=.01 for z in sides.values())
# Keep exact output even if a declared guard fails; no alternate correction. Only one actual C.
app=Append(tj,tb);ti,ai=app.action('Q4e7_new_A_RestAxis_Walk',tt,A);shared={k:v for k,v in ai.items()if np.array_equal(A[k],C[k])};app.action('Q4e7_new_C_Periodic_Walk',tt,C,(ti,shared));app.save(D/'candidate-native.glb')
cj,cb,ch=glb(D/'candidate-native.glb');assert original_exact(tj,tb,cj,cb)
for nm,vals in [('Q4e7_new_A_RestAxis_Walk',A),('Q4e7_new_C_Periodic_Walk',C)]:
 t,ch0=anim(cj,cb,nm);assert np.array_equal(t,tt)and all(np.array_equal(v,ch0[k])for k,v in vals.items())
r.update({'actualCandidateSHA':ch,'actualFrozenA_SHA':ah,'actualNewCOnlyChangedChannels':[tj['nodes'][k[0]]['name']for k in sorted(changed)],'actualSharedChannels':len(shared),'actualOriginalInputExact':True,'actualAllOutsideRowsExact':True,'originalHardRequestedReachInfeasibilityRetained':{k:v['originalWeightedRequestsReachExceededCore']for k,v in Q0['actualNativeKeySummary'].items()},'actualFitAndExportWallSeconds':time.monotonic()-t0})
write(D/'fit-receipt.json',r);print({k:v for k,v in r.items()if k!='actualKeySideGuards'});print({k:{a:b for a,b in z.items()if a!='rows'}for k,z in sides.items()})
