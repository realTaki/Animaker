from source import *
import time,subprocess
def lock(n):
 for l in (D/n).read_text().splitlines():
  h,p=l.split(maxsplit=1);assert S(D/p)==h
def rewrite(role,p,h):
 t=time.perf_counter();b=p.read_bytes();d,rows,original=analyze(role,b);q=J(D/'qualification.json')['roles'][role];assert rows==q['actualRows']
 output=bytearray(b);maps={};rr=[]
 for row in rows:
  i=row['accessorID'];x=original[i];v=row['actualDeclaredVertices'];n=len(x)
  s=time.perf_counter();z=subprocess.run([str(D/'cache_order')],input=struct.pack('<II',v,n)+x.astype('<u4').tobytes(),capture_output=True,check=True,timeout=60);dt=time.perf_counter()-s
  P=np.frombuffer(z.stdout,dtype='<u4');assert P.shape==(n,) and np.array_equal(np.sort(P),np.arange(n))
  f=x[P];assert np.array_equal(f[np.argsort(P)],x) and f.dtype==x.dtype
  o=row['candidateByteOffsetAbsolute'];output[o:o+x.nbytes]=f.tobytes()
  maps[f'a{i}']=P.copy()
  rr.append({'accessorID':i,'nodeID':row['nodeID'],'originalIndexSHA256':H(x.tobytes()),'newIndexSHA256':H(f.tobytes()),'newToOriginalMappingSHA256':H(P.tobytes()),'actualChangedRows':int(np.sum(P!=np.arange(n))),'actualCandidateCacheMisses':cache_stats(f),'actualGreedySeconds':dt})
 z=D/'candidates'/f'{role}.glb'
 with z.open('xb')as o:o.write(output)
 q0=D/'private-permutations'/f'{role}.npz';np.savez_compressed(q0,**maps);total=time.perf_counter()-t
 return {'actualOriginalSHA256':h,'actualCandidateSHA256':S(z),'actualFileBytesA':len(b),'actualFileBytesB':z.stat().st_size,'actualPrivatePermutationDigest':S(q0),'actualAllRoleBuildWallSeconds':total,'actualTotalGreedySubprocessSeconds':sum(x['actualGreedySeconds']for x in rr),'actualRows':rr,'actualCandidateSimulatedMisses':{k:sum(x['actualCandidateCacheMisses'][k]for x in rr)for k in METRICS}}
if __name__=='__main__':
 lock('prereg.sha256');lock('qualification-lock.sha256');assert J(D/'qualification.json')['qualified']
 (D/'candidates').mkdir(exist_ok=False);(D/'private-permutations').mkdir(exist_ok=False)
 rr={}
 for role,(p,h,*_)in SOURCE.items():
  rr[role]=rewrite(role,p,h);print(role,rr[role]['actualCandidateSimulatedMisses'],rr[role]['actualAllRoleBuildWallSeconds'],flush=True)
 dump(D/'candidate-receipt.json',{'scope':'One frozen deterministic ordering per qualified original index stream. Source files not edited; whole output same length, original face inverse mapping, private permutations. Simulated caches not hardware timings.','actualPreregSHA256':S(D/'prereg.sha256'),'actualQualificationSHA256':S(D/'qualification.json'),'roles':rr})
