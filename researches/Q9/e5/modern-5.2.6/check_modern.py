"""Pristine official checker, no 4.3 adapter."""
import bpy,sys,time,hashlib,json
from pathlib import Path
folder,up=map(Path,sys.argv[sys.argv.index('--')+1:])
assert bpy.app.version[:3]==(5,2,6)
assert hashlib.sha256((up/'check_export.py').read_bytes()).hexdigest()=='d9f31444456f5092e908d7624ca09e52ed984ac481ed2a64636018e14dc2fed8'
sys.path.insert(0,str(up));import check_export as c
out={'runtime':bpy.app.version_string,'scope':'pristine upstream presence checker'}
for name in ['A-native.glb','B-modern.glb']:
 t=time.perf_counter()
 try:out[name]=c.run(file=str(folder/name),require=['materials','textures','skin','morphs','animation'],frame=0)
 except Exception as e:out[name]={'error_type':type(e).__name__,'error':str(e)}
 out[name]['seconds']=time.perf_counter()-t;print('CHECK',name,out[name],flush=True)
(folder/'modern-check-receipt.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
