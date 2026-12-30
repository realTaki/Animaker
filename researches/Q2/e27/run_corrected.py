import pathlib,subprocess,sys,time,resource,os,json,hashlib,datetime
r=pathlib.Path(__file__).resolve().parent
assert not (r/'candidate').exists() and not (r/'held').exists()
args=['node','--permission',f'--allow-fs-read={r}/upstream',f'--allow-fs-read={r}/upstream/*',f'--allow-fs-read={r}/train/Job.repaired.json',f'--allow-fs-write={r}/candidate',f'--allow-fs-write={r}/candidate/*','--max-old-space-size=768',str(r/'upstream/agent.cjs'),str(r/'train/Job.repaired.json'),str(r/'candidate')]
env={**os.environ,**{k:'1'for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','UV_THREADPOOL_SIZE']}}
def single():
 os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
t=time.monotonic();start=datetime.datetime.now(datetime.timezone.utc).isoformat()
with (r/'receipts/engine.stdout.json').open('xb') as out,(r/'receipts/engine.stderr.txt').open('xb') as err:
 try:q=subprocess.run(args,cwd=r,env=env,stdout=out,stderr=err,timeout=120,preexec_fn=single);rc=q.returncode
 except subprocess.TimeoutExpired:rc=124
usage=resource.getrusage(resource.RUSAGE_CHILDREN)
run={'start':start,'end':datetime.datetime.now(datetime.timezone.utc).isoformat(),'wallSec':time.monotonic()-t,'maxRSSKiB':usage.ru_maxrss,'childUserSec':usage.ru_utime,'childSystemSec':usage.ru_stime,'exit':rc,'capSec':120,'maxOldSpaceMiB':768,'singleCPU':True,'host':os.uname().nodename,'nodePermission':True}
(r/'receipts/fit-resource.json').write_text(json.dumps(run,indent=2))
print(run)
if rc:print((r/'receipts/engine.stderr.txt').read_text()[-1500:]);sys.exit(1)
D=r/'candidate';report=json.loads((D/'Report.json').read_text());assert set(['Fit.glb','Fit.obj','Fit.json','Report.json','Preview.png']).issubset(x.name for x in D.iterdir())
d={'files':{x.name:hashlib.sha256(x.read_bytes()).hexdigest()for x in sorted(D.iterdir())if x.is_file()},'sizes':{x.name:x.stat().st_size for x in D.iterdir()},'jobSHA':'d9a87656f59d13fef892e6b77886e366d676eeeae07d991d4a1333d68403ff71','heldWasAbsent':not (r/'held').exists(),'originalCLI':True,'engineCommit':'22ed72c23f65a1c6ffe12110f6e3625a2ecdfd8e'}
p=r/'receipts/candidate-freeze.json';p.write_text(json.dumps(d,indent=2));print('frozen',hashlib.sha256(p.read_bytes()).hexdigest(),d['sizes']);print('mesh',report.get('mesh'),'clamped',report.get('clamped'),'warnings',report.get('warnings'),'morphs',report.get('morphs'),'reportKeys',list(report))
