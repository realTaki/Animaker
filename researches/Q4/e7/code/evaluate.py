"""Frozen held-only actual glTF geometry and physical/contact metrics. No optimization."""
import argparse,time,collections,importlib.util
from native import *
OUT=D/'evaluation'
def freeze_check():
 q=json.loads((D/'candidate'/'freeze.json').read_text());assert all(sha(D/k)==v for k,v in q['files'].items());return q
def rms(x):return float(np.sqrt(np.mean(np.asarray(x)**2)))
def degenerate(P,F):
 t=P[F];return set(np.flatnonzero(norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]))<=1e-12).tolist())
def strict_read(path):
 assert sha(path)==P['sharedTools']['canonicalStrictGateSHA256'];spec=importlib.util.spec_from_file_location('strict',path);g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g);return g
def physical(strict,S,M,nodes):
 vv=[];ff=[];labels=[];offsets=[];offset=0
 for i in nodes:
  x=S.deform(M,i);F=S.mesh(i)['I'];vv.append(x);ff.append(F+offset);labels.extend([S.mesh(i)['name']]*len(F));offset+=len(x);offsets.append((len(x),len(F)))
 V0=np.concatenate(vv);F0=np.concatenate(ff);pairs=strict.exact(V0,F0,np.ones(len(F0),bool))
 pairs=set(map(tuple,pairs.tolist()));cats=collections.Counter(' | '.join(sorted([labels[a],labels[b]]))for a,b in pairs)
 deg=degenerate(V0,F0);return pairs,deg,dict(total=len(pairs),self=sum(labels[a]==labels[b] for a,b in pairs),sameSide=sum(labels[a]!=labels[b] and labels[a][-1]==labels[b][-1]for a,b in pairs),crossLeg=sum(labels[a][-1]!=labels[b][-1]for a,b in pairs),category=dict(sorted(cats.items())),degenerate=len(deg),vertices=len(V0),triangles=len(F0),meshCounts=offsets)
def joint_metrics(S,ma,mb,side,L):
 h,k,f=[S.nm[f'{name}_{side}'] for name in ('thigh','calf','foot')];A=ma[[h,k,f],:3,3];B=mb[[h,k,f],:3,3];u=unit(A[2]-A[0]);v=unit(B[2]-B[0]);a=unit(A[1]-A[0]-u*np.dot(A[1]-A[0],u));b=unit(B[1]-B[0]-v*np.dot(B[1]-B[0],v));return dict(boneError=max(float(np.max(abs(norm(np.diff(A,axis=0))-L))),float(np.max(abs(norm(np.diff(B,axis=0))-L)))),kneePoleDot=float(a@b),bendB=angle(B[1]-B[0],B[2]-B[1]),thighDelta=rotangle(ma[h,:3,:3],mb[h,:3,:3]),calfDelta=rotangle(ma[k,:3,:3],mb[k,:3,:3]),ankleDelta=rotangle(ma[f,:3,:3],mb[f,:3,:3]),correction=(B-A).tolist())
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--target',required=True);ap.add_argument('--strict-gate',required=True);a=ap.parse_args()
 t0=time.monotonic();fr=freeze_check();assert not OUT.exists();strict=strict_read(a.strict_gate);tj,tb,th=glb(a.target,P['target']['glbSHA256']);cj,cb,ch=glb(D/'candidate'/'retarget.glb');assert original_exact(tj,tb,cj,cb);S=Scene(cj,cb)
 t,A=anim(cj,cb,'Q4e7_A_RestAxis_Walk');tt,B=anim(cj,cb,'Q4e7_B_BoundedContact_Walk');assert np.array_equal(t,tt)
 bm=bind(tj,tb);finfo={side:S.foot(side)for side in 'lr'};bindlength={side:norm(np.diff(np.asarray([bm[f'{n}_{side}'][:3,3]for n in ('thigh','calf','foot')]),axis=0))for side in 'lr'}
 anchors={};keyA={};keyB={}
 for k in range(len(t)):keyA[k]=S.world(A,k=k);keyB[k]=S.world(B,k=k)
 for side,(i,face,other) in finfo.items():
  k=P['fixedMaterialContact'][side]['anchorNativeKey'];P0=S.deform(keyA[k],i);F=S.mesh(i)['I'];anchors[side]=(P0[F[face]].mean(0),P0[F[other]].mean(1),phase(side,t[k])[2])
 root=S.nm['root'];allowed={(S.nm[f'{x}_{side}'],'rotation')for side in 'lr' for x in ('thigh','calf','foot')};protected=all(np.array_equal(A[k],B[k])for k in A if k not in allowed)
 keyrows=[]
 for k,tk in enumerate(t):
  rec={}
  for side in 'lr':
   q,u,n=phase(side,tk);w=weight(u);m=joint_metrics(S,keyA[k],keyB[k],side,bindlength[side]);same=all(np.array_equal(A[S.nm[f'{x}_{side}'],'rotation'][k],B[S.nm[f'{x}_{side}'],'rotation'][k])for x in ('thigh','calf','foot'))
   rec[side]={'index':k,'phase':q,'u':u,'influence':w,'protectedRowsExact':bool(same) if w==0 else None,**m}
  keyrows.append(rec)
 M={};hold=[];mid=(t[:-1].astype(float)+t[1:].astype(float))/2;assert len(mid)==84
 for k,mt in enumerate(mid):
  ma=S.world(A,t=mt,tt=t);mb=S.world(B,t=mt,tt=t);M[k]=(ma,mb);rr={}
  for side,(i,face,other) in finfo.items():
   q,u,step=phase(side,mt);w=weight(u);pa,pb,step0=anchors[side];delta=np.array([0.,0.,(step-step0)*V*T]);pa=pa+delta;pb=pb+delta;F=S.mesh(i)['I'];metrics={}
   for label,mat in [('A',ma),('B',mb)]:
    x=S.deform(mat,i);sample=x[F[other]].mean(1);anchor=x[F[face]].mean(0);metrics[label]=dict(tangentSamplesMetres=norm((sample-pb)[:,[0,2]]).tolist(),meanAbsNormalGapMetres=float(np.mean(abs(sample[:,1]))),normalSamplesMetres=sample[:,1].tolist(),minYMetres=float(x[:,1].min()),penetrationMetres=float(max(0,-x[:,1].min())),anchorHorizontalMetres=float(norm((anchor-pa)[[0,2]])),anchorHeightMetres=float(anchor[1]))
   outside=weight(phase(side,t[k])[1])==0 and weight(phase(side,t[k+1])[1])==0
   m=joint_metrics(S,ma,mb,side,bindlength[side]);core=.25<=u<=.47;ramp=(.18<=u<.25 or .47<u<=.54)
   rr[side]=dict(phase=q,u=u,step=step,influence=w,core=bool(core),ramp=bool(ramp),arms=metrics,protectedTransformMaxAbs=float(np.max(abs(ma[[S.nm[f'{x}_{side}']for x in ('thigh','calf','foot','ball')]]-mb[[S.nm[f'{x}_{side}']for x in ('thigh','calf','foot','ball')]]))) if outside else None,**m)
  hold.append(dict(index=k,time=float(mt),sides=rr))
 for side in 'lr':
  assert [r['index'] for r in hold if r['sides'][side]['core']]==P['held']['coreIntervals'][side]
  assert [r['index'] for r in hold if r['sides'][side]['ramp']]==P['held']['rampIntervals'][side]
 agg={};allTang={k:[]for k in 'AB'};allNorm={k:[]for k in 'AB'}
 for side in 'lr':
  h=[r['sides'][side]for r in hold if r['sides'][side]['core']];out={}
  for arm in 'AB':
   xx=np.concatenate([r['arms'][arm]['tangentSamplesMetres']for r in h]);yy=np.concatenate([r['arms'][arm]['normalSamplesMetres']for r in h]);allTang[arm].extend(xx);allNorm[arm].extend(yy)
   out[arm]=dict(tangentRMSMetres=rms(xx),normalMeanAbsMetres=float(np.mean(abs(yy))),maxCorePenetrationMetres=max(r['arms'][arm]['penetrationMetres']for r in h),maxCoreAnchorHorizontalMetres=max(r['arms'][arm]['anchorHorizontalMetres']for r in h))
  agg[side]=out
 total={arm:dict(tangentRMSMetres=rms(allTang[arm]),normalMeanAbsMetres=float(np.mean(abs(np.asarray(allNorm[arm])))),maxCorePenetrationMetres=max(agg[s][arm]['maxCorePenetrationMetres']for s in 'lr'))for arm in 'AB'}
 g1=total['B']['tangentRMSMetres']<=.5*total['A']['tangentRMSMetres'] and total['B']['tangentRMSMetres']<=.005 and all(agg[s]['B']['tangentRMSMetres']<=agg[s]['A']['tangentRMSMetres']+.001 for s in 'lr')
 noncore=max(r['sides'][s]['arms']['B']['penetrationMetres']-r['sides'][s]['arms']['A']['penetrationMetres'] for r in hold for s in 'lr' if not r['sides'][s]['core'])
 g2=total['B']['normalMeanAbsMetres']<=.9*total['A']['normalMeanAbsMetres'] and total['B']['maxCorePenetrationMetres']<=.003 and noncore<=.001
 bake=json.loads((D/'candidate'/'bake-receipt.json').read_text());activekeys=[ro[s] for r,ro in enumerate(keyrows)for s in 'lr' if ro[s]['influence']>0];allkeys=[ro[s]for ro in keyrows for s in 'lr'];allheld=[ro['sides'][s]for ro in hold for s in 'lr'];activeheld=[h for h in allheld if h['protectedTransformMaxAbs'] is None]
 coreBake=[r['sides'][s]for r in bake['rows']for s in 'lr' if .25<=r['sides'][s]['u']<=.47]
 keyGuard=dict(coreCapCount=sum(x['cap']for x in coreBake),coreReachCount=sum(x['clampedReach']for x in coreBake),allKeyCapCount=sum(x.get('cap',False)for r in bake['rows']for x in r['sides'].values()),allKeyReachCount=sum(x.get('clampedReach',False)for r in bake['rows']for x in r['sides'].values()),maxBoneErrorMetres=max(x['boneError']for x in allkeys+allheld),minActiveKneePoleDot=min(x['kneePoleDot']for x in activekeys+activeheld),minActiveBendDegrees=min(x['bendB']for x in activekeys+activeheld),maxThighDeltaDegrees=max(x['thighDelta']for x in allkeys+allheld),maxCalfDeltaDegrees=max(x['calfDelta']for x in allkeys+allheld),maxAnkleDeltaKeyDegrees=max(x['ankleDelta']for x in allkeys),maxAnkleDeltaHeldDegrees=max(x['ankleDelta']for x in allheld),protectedOriginalChannelsExact=bool(protected),protectedRowsExact=all(x['protectedRowsExact']for x in allkeys if x['protectedRowsExact'] is not None),protectedHeldMaxAbs=max(x['protectedTransformMaxAbs']for x in allheld if x['protectedTransformMaxAbs'] is not None))
 g3=keyGuard['coreCapCount']==keyGuard['coreReachCount']==0 and keyGuard['maxBoneErrorMetres']<=1e-6 and keyGuard['minActiveKneePoleDot']>0 and keyGuard['minActiveBendDegrees']>=2 and max(keyGuard['maxThighDeltaDegrees'],keyGuard['maxCalfDeltaDegrees'])<=15 and keyGuard['maxAnkleDeltaKeyDegrees']<=.01 and keyGuard['maxAnkleDeltaHeldDegrees']<=1 and keyGuard['protectedOriginalChannelsExact'] and keyGuard['protectedRowsExact'] and keyGuard['protectedHeldMaxAbs']<1e-10
 poseEnd={};rootA=keyA[len(t)-1][root,:3,3]-keyA[0][root,:3,3];rootB=keyB[len(t)-1][root,:3,3]-keyB[0][root,:3,3]
 nodeids=sorted({k[0]for k in A});ends={}
 for arm,Z in [('A',keyA),('B',keyB)]:
  ends[arm]=norm(Z[len(t)-1][nodeids,:3,3]-Z[0][nodeids,:3,3]-(Z[len(t)-1][root,:3,3]-Z[0][root,:3,3]))
 events=[]
 for side in 'lr':
  ds=np.asarray([r['sides'][side]['correction'] for r in hold])
  for name,u in [('rampStart',.18),('coreStart',.25),('coreEnd',.47),('rampEnd',.54),('loopSeam',None)]:
   te=0. if u is None else ((u*STANCE+P['source']['footfallStarts'][side]-ST)%1)*T;
   k=int(np.argmin(np.minimum(abs(mid-te),T-abs(mid-te))));prev=(k-1)%len(mid);nxt=(k+1)%len(mid)
   dt1=(mid[k]-mid[prev])%T;dt2=(mid[nxt]-mid[k])%T;v1=(ds[k]-ds[prev])/dt1;v2=(ds[nxt]-ds[k])/dt2;jump=norm(v2-v1)
   events.append(dict(side=side,event=name,eventTime=float(te),nearestMidpoint=k,kneeCorrectionVelocityJumpMps=float(jump[1]),ankleCorrectionVelocityJumpMps=float(jump[2])))
 g4data=dict(rootDisplacementA=rootA.tolist(),rootDisplacementB=rootB.tolist(),maxRootRelativeEndpointDriftA=float(ends['A'].max()),maxRootRelativeEndpointDriftB=float(ends['B'].max()),maxAdditionalEndpointDrift=float(np.max(ends['B']-ends['A'])),maxCorrectionVelocityJumpMps=max(max(r['kneeCorrectionVelocityJumpMps'],r['ankleCorrectionVelocityJumpMps'])for r in events),events=events)
 g4=norm(rootA-[0,0,V*T])<=1e-6 and norm(rootB-[0,0,V*T])<=1e-6 and protected and g4data['maxAdditionalEndpointDrift']<=.0005 and g4data['maxCorrectionVelocityJumpMps']<=.12
 # Hold strictly once; save each exact event universe and actual numerical summary as progress.
 OUT.mkdir();rec=dict(scope=P['decision'],freezeSHA256=sha(D/'candidate'/'freeze.json'),sourceSHA256=bake['sourceSHA256'],targetSHA256=th,candidateSHA256=ch,core=agg,allCore=total,maxNoncoreAddedPenetrationMetres=float(noncore),lowBaseline=bool(total['A']['tangentRMSMetres']<=.002),poseGuards=keyGuard,loop=g4data,held=hold,keys=keyrows,physical=[],numericGates={'G1':bool(g1),'G2':bool(g2),'G3':bool(g3),'G4':bool(g4)})
 write(OUT/'physical-result.json',rec)
 print('CORE',total,'GATES',rec['numericGates'],'guard',keyGuard,'loop',g4data['maxCorrectionVelocityJumpMps'],flush=True)
 nodes=[P['target']['footMeshes'][side][x]for side in 'lr'for x in ('bareLeg','suedeBoot','weltAndSole','outsole')]
 rawPairs={}
 for k in P['held']['physicalAndNativeSampleIntervals']:
  s0=time.monotonic();as_,ad,ar=physical(strict,S,M[k][0],nodes);bs,bd,br=physical(strict,S,M[k][1],nodes)
  rr=dict(index=k,time=float(mid[k]),A=ar,B=br,newStrictPairs=len(bs-as_),removedStrictPairs=len(as_-bs),newDegenerate=len(bd-ad),seconds=time.monotonic()-s0)
  rec['physical'].append(rr);rawPairs[str(k)]={'A':sorted(as_),'B':sorted(bs),'degA':sorted(ad),'degB':sorted(bd)}
  write(OUT/'physical-result.json',rec);print('STRICT',k,ar['total'],br['total'],'new',rr['newStrictPairs'],'seconds',rr['seconds'],flush=True)
 rec['numericGates']['G5']=all(x['newStrictPairs']==0 and x['newDegenerate']==0 for x in rec['physical']);rec['seconds']=time.monotonic()-t0
 write(OUT/'strict-pairs-private.json',rawPairs);rec['actualPairSetSHA256']=sha(OUT/'strict-pairs-private.json');write(OUT/'physical-result.json',rec)
 print('FINAL',rec['numericGates'],'seconds',rec['seconds'],flush=True)
if __name__=='__main__':main()
