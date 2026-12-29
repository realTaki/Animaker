import sys,json,time,hashlib
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent;O=Path(sys.argv[1]);sys.path.insert(0,str(O));from reduce import reduce,repair,topo
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
a=np.load(D/'PC-source-private.npz');m=np.load(D/'masks-private.npz');W,_=repair(a);F0=a['F'];rows={}
for k in 'AB':
 lock=m[k+'_lock'];prot=m[k+'_protect'];out,ct,hist,sec=reduce(a,W,lock,prot,[16508]);ids,F,n=out[16508]
 z=np.searchsorted(ids,np.where(prot)[0]);assert z.max()<len(ids) and np.array_equal(ids[z],np.where(prot)[0]) and np.array_equal(F[z],F0[ids[z]]) and np.isin(np.flatnonzero(lock),np.unique(F)).all()
 np.savez_compressed(D/(k+'-selection.npz'),F=F,source_face_ids=ids,locked=lock,protected_faces=prot,collapse_history=np.asarray(hist[:n]))
 rows[k]={'target_reached':len(F)==16508,'whole':topo(a['P'],F),'local_triangles':int(m['roi'][ids].sum()),'actual_protected_faces_exact':True,'all_locked_vertices_retained':True,'actual_collapses':n,'rejections':ct,'seconds':sec,'selection_sha':sha(D/(k+'-selection.npz'))}
 print(k,rows[k],flush=True)
(D/'fit-receipt.json').write_text(json.dumps(rows,indent=2)+'\n')
