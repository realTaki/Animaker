"""Process-only measured wrapper. No scientific code modification."""
import subprocess,resource,time,json,sys,os
t=time.monotonic();f=sys.argv[1];cmd=sys.argv[2:]
r=subprocess.run(cmd)
u=resource.getrusage(resource.RUSAGE_CHILDREN)
out={'command':cmd,'returncode':r.returncode,'wall_seconds':time.monotonic()-t,'cpu_user_s':u.ru_utime,'cpu_system_s':u.ru_stime,'max_RSS_KiB':u.ru_maxrss,'host_machine':os.uname().machine,'cpu_threads_cap':os.environ.get('OPENBLAS_NUM_THREADS')}
open(f,'w').write(json.dumps(out,indent=2)+'\n')
print(json.dumps(out),flush=True);raise SystemExit(r.returncode)
