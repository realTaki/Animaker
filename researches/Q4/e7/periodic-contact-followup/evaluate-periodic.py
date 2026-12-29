"""New actual current-role pair evaluation, fixed new quarter/threequarter native times.
No fitter calls or original old-pair held replay. Historical strict predicate exact restored from original source commit."""
from native import *
import time,collections,importlib.util,sys
from PIL import Image
D=Path(__file__).resolve().parent;E=D/'evaluation';Q=json.loads((D/'qualification.json').read_text());fit=json.loads((D/'fit-receipt.json').read_text());t0=time.monotonic()
for line in (D/'candidate-freeze.sha256').read_text().splitlines():
 h,n=line.split(maxsplit=1);assert sha(D/n.strip())==h
assert sha(D/'strict-historical.py')==P['sharedTools']['canonicalStrictGateSHA256'];spec=importlib.util.spec_from_file_location('strict',D/'strict-historical.py');strict=importlib.util.module_from_spec(spec);spec.loader.exec_module(strict)
sys.path.insert(0,'${ANIMAKE_PRIOR_RASTER_STUDY}');import render
assert not E.exists();E.mkdir()
tj,tb,th=glb(P['target']['path'],P['target']['glbSHA256']);cj,cb,ch=glb(D/'candidate-native.glb',fit['actualCandidateSHA']);assert original_exact(tj,tb,cj,cb)
S=Scene(cj,cb);t,A=anim(cj,cb,'Q4e7_new_A_RestAxis_Walk');tt,C=anim(cj,cb,'Q4e7_new_C_Periodic_Walk');assert np.array_equal(t,tt)
aj,ab,ah=glb(D/'A-native.glb',Q['nativeA_SHA']);ta,aa=anim(aj,ab,'Q4e7_new_A_RestAxis_Walk');assert np.array_equal(t,ta)and all(np.array_equal(A[k],aa[k])for k in A)
bm=bind(tj,tb);finfo={side:S.foot(side)for side in 'lr'};bindL={s:norm(np.diff(np.asarray([bm[f'{n}_{s}'][:3,3]for n in ('thigh','calf','foot')]),axis=0))for s in 'lr'}
anchors={};keyA={k:S.world(A,k=k)for k in range(len(t))};keyC={k:S.world(C,k=k)for k in range(len(t))}
for side,(i,f,o)in finfo.items():
 k=P['fixedMaterialContact'][side]['anchorNativeKey'];p=S.deform(keyA[k],i);F=S.mesh(i)['I'];anchors[side]=(p[F[f]].mean(0),p[F[o]].mean(1),phase(side,t[k])[2])
root=S.nm['root'];allowed={(S.nm[f'{x}_{s}'],'rotation')for s in 'lr'for x in ('thigh','calf','foot')};protected=all(np.array_equal(A[k],C[k])for k in A if k not in allowed)
def rms(x):return float(np.sqrt(np.mean(np.asarray(x)**2)))
def jmetric(a,b,s):
 ids=[S.nm[f'{x}_{s}']for x in ('thigh','calf','foot')];p=a[ids,:3,3];q=b[ids,:3,3];u=unit(p[2]-p[0]);v=unit(q[2]-q[0]);x=unit(p[1]-p[0]-u*np.dot(p[1]-p[0],u));y=unit(q[1]-q[0]-v*np.dot(q[1]-q[0],v));z=bindL[s]
 return {'boneError':max(float(abs(norm(np.diff(p,axis=0))-z).max()),float(abs(norm(np.diff(q,axis=0))-z).max())),'kneePoleDot':float(x@y),'bendC':angle(q[1]-q[0],q[2]-q[1]),'thighDelta':rotangle(a[ids[0],:3,:3],b[ids[0],:3,:3]),'calfDelta':rotangle(a[ids[1],:3,:3],b[ids[1],:3,:3]),'ankleDelta':rotangle(a[ids[2],:3,:3],b[ids[2],:3,:3]),'actualFKReachFraction':float(norm(q[2]-q[0])/z.sum()),'correction':(q-p).tolist(),'actualAnkleCorrectionMm':float(norm(q[2]-p[2])*1000)}
keys=[]
for k,tk in enumerate(t):
 z={}
 for s in 'lr':
  _,u,_=phase(s,tk);w=weight(u);same=all(np.array_equal(A[S.nm[f'{x}_{s}'],'rotation'][k],C[S.nm[f'{x}_{s}'],'rotation'][k])for x in ('thigh','calf','foot'))
  z[s]={'index':k,'u':u,'influence':w,'protectedRowsExact':bool(same)if w==0 else None,**jmetric(keyA[k],keyC[k],s)}
 keys.append(z)
M={};hold=[]
for k in range(84):
 for q0 in (.25,.75):
  tm=float(t[k])+(float(t[k+1])-float(t[k]))*q0;ma=S.world(A,t=tm,tt=t);mc=S.world(C,t=tm,tt=t);i0=len(hold);M[i0]=(ma,mc);z={}
  for side,(i,face,other)in finfo.items():
   q,u,step=phase(side,tm);w=weight(u);p0,pb,n0=anchors[side];d=np.array([0.,0.,(step-n0)*V*T]);p0=p0+d;pb=pb+d;F=S.mesh(i)['I'];me={}
   for label,mat in [('A',ma),('C',mc)]:
    x=S.deform(mat,i);sm=x[F[other]].mean(1);ar=x[F[face]].mean(0);me[label]={'tangentSamplesMetres':norm((sm-pb)[:,[0,2]]).tolist(),'normalSamplesMetres':sm[:,1].tolist(),'meanAbsNormalGapMetres':float(np.mean(abs(sm[:,1]))),'minYMetres':float(x[:,1].min()),'penetrationMetres':float(max(0,-x[:,1].min())),'anchorHorizontalMetres':float(norm((ar-p0)[[0,2]])),'anchorHeightMetres':float(ar[1])}
   outside=weight(phase(side,t[k])[1])==0 and weight(phase(side,t[k+1])[1])==0;nodes=[S.nm[f'{p}_{side}']for p in ('thigh','calf','foot','ball')]
   z[side]={'phase':q,'u':u,'step':step,'influence':w,'core':bool(.25<=u<=.47),'ramp':bool(.18<=u<.25 or .47<u<=.54),'arms':me,'protectedTransformMaxAbs':float(abs(ma[nodes]-mc[nodes]).max())if outside else None,**jmetric(ma,mc,side)}
  hold.append({'index':i0,'interval':k,'fraction':q0,'time':tm,'sides':z})
assert len(hold)==168
agg={};allTang={k:[]for k in 'AC'};allNorm={k:[]for k in 'AC'}
for side in 'lr':
 h=[r['sides'][side]for r in hold if r['sides'][side]['core']];row={}
 for arm in 'AC':
  tx=np.concatenate([r['arms'][arm]['tangentSamplesMetres']for r in h]);ny=np.concatenate([r['arms'][arm]['normalSamplesMetres']for r in h]);allTang[arm].extend(tx);allNorm[arm].extend(ny)
  row[arm]={'tangentRMSMetres':rms(tx),'normalMeanAbsMetres':float(np.mean(abs(ny))),'maxCorePenetrationMetres':max(r['arms'][arm]['penetrationMetres']for r in h),'maxCoreAnchorHorizontalMetres':max(r['arms'][arm]['anchorHorizontalMetres']for r in h),'actualCoreTimes':len(h),'actualMaterialSamples':len(tx)}
 agg[side]=row
total={a:{'tangentRMSMetres':rms(allTang[a]),'normalMeanAbsMetres':float(np.mean(abs(np.asarray(allNorm[a])))),'maxCorePenetrationMetres':max(agg[s][a]['maxCorePenetrationMetres']for s in 'lr')}for a in 'AC'}
g1=total['C']['tangentRMSMetres']<=.5*total['A']['tangentRMSMetres'] and total['C']['tangentRMSMetres']<=.005 and all(agg[s]['C']['tangentRMSMetres']<=agg[s]['A']['tangentRMSMetres']+.001 for s in 'lr')
noncore=max(r['sides'][s]['arms']['C']['penetrationMetres']-r['sides'][s]['arms']['A']['penetrationMetres']for r in hold for s in 'lr'if not r['sides'][s]['core'])
g2=total['C']['normalMeanAbsMetres']<=.9*total['A']['normalMeanAbsMetres'] and total['C']['maxCorePenetrationMetres']<=.003 and noncore<=.001
ak=[z[s]for z in keys for s in 'lr' if z[s]['influence']>0];allk=[z[s]for z in keys for s in 'lr'];allh=[z['sides'][s]for z in hold for s in 'lr'];ah=[z for z in allh if z['protectedTransformMaxAbs']is None]
corek=[z for z in allk if z['influence']>=1-1e-9];coreh=[z for z in allh if z['core']]
g3row={'actualMaxCoreFKReachFraction':max(z['actualFKReachFraction']for z in corek+coreh),'actualMaxActiveAnkleCorrectionMm':max(z['actualAnkleCorrectionMm']for z in ak+ah),'maxBoneErrorMetres':max(z['boneError']for z in allk+allh),'minActiveKneePoleDot':min(z['kneePoleDot']for z in ak+ah),'minActiveBendDegrees':min(z['bendC']for z in ak+ah),'maxThighDeltaDegrees':max(z['thighDelta']for z in allk+allh),'maxCalfDeltaDegrees':max(z['calfDelta']for z in allk+allh),'maxAnkleDeltaKeyDegrees':max(z['ankleDelta']for z in allk),'maxAnkleDeltaHeldDegrees':max(z['ankleDelta']for z in allh),'protectedOriginalChannelsExact':bool(protected),'protectedRowsExact':all(z['protectedRowsExact']for z in allk if z['protectedRowsExact']is not None),'protectedHeldMaxAbs':max(z['protectedTransformMaxAbs']for z in allh if z['protectedTransformMaxAbs']is not None),'originalHardRequestInfeasibleCore':fit['originalHardRequestedReachInfeasibilityRetained'],'actualNoPoseClamp':True}
g3= g3row['actualMaxCoreFKReachFraction']<=.9985 and g3row['actualMaxActiveAnkleCorrectionMm']<=25 and g3row['maxBoneErrorMetres']<=1e-6 and g3row['minActiveKneePoleDot']>0 and g3row['minActiveBendDegrees']>=2 and max(g3row['maxThighDeltaDegrees'],g3row['maxCalfDeltaDegrees'])<=15 and g3row['maxAnkleDeltaKeyDegrees']<=.01 and g3row['maxAnkleDeltaHeldDegrees']<=1 and protected and g3row['protectedRowsExact'] and g3row['protectedHeldMaxAbs']<1e-10
rootA=keyA[84][root,:3,3]-keyA[0][root,:3,3];rootC=keyC[84][root,:3,3]-keyC[0][root,:3,3];nodeids=sorted({k[0]for k in A});end={arm:norm(ks[84][nodeids,:3,3]-ks[0][nodeids,:3,3]-(ks[84][root,:3,3]-ks[0][root,:3,3]))for arm,ks in [('A',keyA),('C',keyC)]}
events=[];times=np.array([r['time']for r in hold])
for side in 'lr':
 ds=np.array([r['sides'][side]['correction']for r in hold])
 for name,u in [('rampStart',.18),('coreStart',.25),('coreEnd',.47),('rampEnd',.54),('loopSeam',None)]:
  te=0. if u is None else ((u*STANCE+P['source']['footfallStarts'][side]-ST)%1)*T;k=int(np.argmin(np.minimum(abs(times-te),T-abs(times-te))));pr=(k-1)%len(times);nx=(k+1)%len(times);v1=(ds[k]-ds[pr])/((times[k]-times[pr])%T);v2=(ds[nx]-ds[k])/((times[nx]-times[k])%T);j=norm(v2-v1);events.append({'side':side,'event':name,'eventTime':float(te),'nearestHeldIndex':k,'kneeCorrectionVelocityJumpMps':float(j[1]),'ankleCorrectionVelocityJumpMps':float(j[2])})
loop={'rootDisplacementA':rootA.tolist(),'rootDisplacementC':rootC.tolist(),'maxRootRelativeEndpointDriftA':float(end['A'].max()),'maxRootRelativeEndpointDriftC':float(end['C'].max()),'actualMaxAdditionalEndpointDrift':float(np.max(end['C']-end['A'])),'actualMaxCorrectionVelocityJumpMps':max(max(z['kneeCorrectionVelocityJumpMps'],z['ankleCorrectionVelocityJumpMps'])for z in events),'events':events}
g4=norm(rootA-[0,0,V*T])<=1e-6 and norm(rootC-[0,0,V*T])<=1e-6 and protected and loop['actualMaxAdditionalEndpointDrift']<=.0005 and loop['actualMaxCorrectionVelocityJumpMps']<=.12
r={'scope':'New actual R212/current native role pair, 168 newly held actual subframes. Original hard desired pin infeasibility retained, actual soft FK correction. No old-pair replication.','actualCandidateFreezeSHA256':sha(D/'candidate-freeze.sha256'),'sourceSHA':Q['sourceSHA'],'targetSHA':th,'candidateSHA':ch,'actualFrozenAKeysExact':True,'actualStrictPredicateSHA256':sha(D/'strict-historical.py'),'core':agg,'allCore':total,'maxNoncoreAddedPenetrationM':float(noncore),'lowBaseline':bool(total['A']['tangentRMSMetres']<=.002),'poseGuards':g3row,'loop':loop,'held':hold,'keys':keys,'physical':[],'numericGates':{'G1':bool(g1),'G2':bool(g2),'G3':bool(g3),'G4':bool(g4)}}
write(E/'physical-result.json',r);print('CORE',total,'gates',r['numericGates'],'guard',g3row,'loop',loop['actualMaxCorrectionVelocityJumpMps'],flush=True)
nodes=[P['target']['footMeshes'][s][p]for s in 'lr'for p in ('bareLeg','suedeBoot','weltAndSole','outsole')];physicalroster=[2*k+(j%2)for j,k in enumerate([3,7,10,38,44,49,51,80,83])];raw={};native={};views=[(90,0),(35,5)]
for i0 in physicalroster:
 t1=time.monotonic();ma,mc=M[i0];x={};capture={}
 for arm,mat in [('A',ma),('C',mc)]:
  VV=[];FF=[];labels=[];off=0;parts=[];partrows={};f0=0
  for n in nodes:
   pp=S.deform(mat,n);F=S.mesh(n)['I'];VV.append(pp);FF.append(F+off);labels.extend([S.mesh(n)['name']]*len(F));partrows[str(n)]=pp.tolist();parts.append({'node':n,'name':S.mesh(n)['name'],'V':len(pp),'T':len(F),'faceOffset':f0});off+=len(pp);f0+=len(F)
  P0=np.vstack(VV);F0=np.vstack(FF);pair=strict.exact(P0,F0,np.ones(len(F0),bool));pairs=set(map(tuple,pair.tolist()));tx=P0[F0];deg=set(np.flatnonzero(norm(np.cross(tx[:,1]-tx[:,0],tx[:,2]-tx[:,0]))<=1e-12).tolist());cats=collections.Counter(' | '.join(sorted((labels[a],labels[b])))for a,b in pairs)
  x[arm]={'total':len(pairs),'categories':dict(cats),'degenerate':len(deg),'parts':parts,'V':len(P0),'T':len(F0)};capture[arm]={'pairs':sorted(pairs),'degenerate':sorted(deg)};native.setdefault(str(i0),{})[arm]=partrows
  np.savez_compressed(E/f'{i0}-{arm}-actual.npz',P=P0,F=F0,root=mat[root,:3,3],pairs=pair)
  P0=P0-mat[root,:3,3]-np.array([0,.35,0])# diagnostic same root-follow camera, no geometry change
  for j,(yaw,elev)in enumerate(views):
   _,cl,wi,*_=render.render(P0,F0,yaw,elev,.95,410);Image.fromarray(cl).save(E/f'{i0}-{arm}-{j}-clay.png');Image.fromarray(wi).save(E/f'{i0}-{arm}-{j}-wire.png')
 a=set(map(tuple,capture['A']['pairs']));c=set(map(tuple,capture['C']['pairs']));da=set(capture['A']['degenerate']);dc=set(capture['C']['degenerate']);row={'heldIndex':i0,'interval':hold[i0]['interval'],'fraction':hold[i0]['fraction'],'time':hold[i0]['time'],'arms':x,'newExactStrictPairs':len(c-a),'removedExactStrictPairs':len(a-c),'newDegenerate':len(dc-da),'elapsedSeconds':time.monotonic()-t1}
 r['physical'].append(row);raw[str(i0)]=capture;print('STRICT',row['interval'],row['fraction'],x['A']['total'],x['C']['total'],'new',row['newExactStrictPairs'],flush=True)
write(E/'strict-pairs-private.json',raw);write(E/'native-positions-private.json',native);r['actualPairSetSHA256']=sha(E/'strict-pairs-private.json');r['actualNativePositionSHA256']=sha(E/'native-positions-private.json');r['numericGates']['G5']=all(z['newExactStrictPairs']==0 and z['newDegenerate']==0 for z in r['physical']);r['actualEvalSeconds']=time.monotonic()-t0;write(E/'physical-result.json',r);print('FINAL',r['numericGates'],'seconds',r['actualEvalSeconds'])
