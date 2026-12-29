import resource,subprocess,time,sys,json,platform
from pathlib import Path
t=time.perf_counter()
r=subprocess.run(sys.argv[2:])
u=resource.getrusage(resource.RUSAGE_CHILDREN)
Path(sys.argv[1]).write_text(json.dumps({'argv':sys.argv[2:],'host':platform.node(),'returncode':r.returncode,'wall_seconds':time.perf_counter()-t,'cpu_user_seconds':u.ru_utime,'cpu_system_seconds':u.ru_stime,'peak_rss_kib':u.ru_maxrss},indent=2)+'\n')
raise SystemExit(r.returncode)
