"""Prepare local-only coefficient parity packet from independently replayed Q9/e20 and Q9/e21."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--e20-run',type=Path,required=True);p.add_argument('--e21-run',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
out=[]
for case,folder,rows,cols,nu,nv,spec in [
 ('Q9/e20',a.e20_run,7,11,4,5,{'degree':2,'hinges':[{'knot':.5,'power':1},{'knot':5/6,'power':1}]}),
 ('Q9/e21',a.e21_run,8,19,6,6,{'degree':3,'hinges':[{'knot':3/7,'power':1},{'knot':4/7,'power':1}]})]:
 fit=folder/'fit'/'B';q=np.load(fit/'coefficients.npy',allow_pickle=False);z=np.load(fit/'mesh.npz',allow_pickle=False)
 r=json.loads((folder/'actual-eval/result.json').read_text())['all_arms']['B']['fit'];assert r['coefficient_sha256']==sha(fit/'coefficients.npy') and r['mesh_sha256']==sha(fit/'mesh.npz')
 out.append({'case':case,'rows':rows,'cols':cols,'spec':spec,'control':q.reshape(nu,nv,3).transpose(1,0,2).tolist(),'actual_vertices':z['vertices'].tolist(),'coefficient_sha256':sha(fit/'coefficients.npy'),'mesh_sha256':sha(fit/'mesh.npz')})
assert not a.out.exists();a.out.write_text(json.dumps({'cases':out},allow_nan=False)+'\n')
