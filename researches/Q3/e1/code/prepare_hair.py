"""Reproduce original private weld/component input from extracted real FBX data; no asset embedded."""
import json,sys,numpy as np
from pathlib import Path
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
D=Path(sys.argv[1]);asset=sys.argv[2]
h=[x for x in json.loads((D/'private-geometry.json').read_text())if 'hair material' in x['name']]
assert len(h)==1;v=np.asarray(h[0]['V']);f=np.asarray(h[0]['F'])
def components(w,g):
 e=np.concatenate([g[:,[0,1]],g[:,[1,2]],g[:,[2,0]]]);a=csr_matrix((np.ones(len(e)),(e[:,0],e[:,1])),shape=(len(w),len(w)))
 return connected_components(a,directed=False)[1]
if asset=='keqing':
 w,inv=np.unique(v,axis=0,return_inverse=True);g=inv[f];ids=components(w,g);raw=components(v,f)
 assert (len(v),len(w),len(f),len(g))==(3083,1897,3608,3608)
 np.savez_compressed(D/'private-hair-components.npz',V=w,F=g,labels=ids,rawV=v,rawF=f,rawComponent=raw,rawToWeld=inv)
elif asset=='ayaka':
 _,idx,inv=np.unique(np.round(v,8),axis=0,return_index=True,return_inverse=True);w=v[idx];g=inv[f]
 good=(g[:,0]!=g[:,1])&(g[:,1]!=g[:,2])&(g[:,2]!=g[:,0]);g=g[good];ids=components(w,g)
 assert (len(v),len(w),len(f),len(g))==(2973,2107,3855,3855)
 np.savez_compressed(D/'private-hair.npz',V=w,F=g,labels=ids)
else:raise ValueError(asset)
