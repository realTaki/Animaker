"""Supplementary declared one-sided geometry/mouth protection check, no fitting."""
from pathlib import Path
import json,hashlib,argparse,numpy as np

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('readback',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
 r=json.loads((a.readback/'receipt.json').read_text());parts={m['id']:m for m in r['mesh_contract']};n=sum(z['V'] for z in parts.values());seq={s['name']:s['rows'] for s in r['frames']}
 def load(q):
  f=a.readback/q['file'];assert sha(f)==q['sha256'];return np.fromfile(f,'<f8').reshape(n,3)
 def delta(P,Q,ids):return float(max(np.linalg.norm(P[z['offset']:z['offset']+z['V']]-Q[z['offset']:z['offset']+z['V']],axis=1).max()for i in ids for z in [parts[i]]))
 out={}
 for side,k in [('L',0),('R',1)]:
  rows=seq[f'Q4e8_T_s{k:02d}'];base=load(rows[0]);own=range(59,71)if side=='L'else range(72,84);other=range(72,84)if side=='L'else range(59,71)
  d=[{'frame':i,'source_id':q['id'],'own_max_delta_m':delta(P,base,own),'opposite_max_delta_m':delta(P,base,other),'face_max_delta_m':delta(P,base,[196])}for i,q in enumerate(rows)for P in [load(q)]]
  out[side]={'rows':d,'opposite_exact':all(z['opposite_max_delta_m']==0 for z in d),'face_exact':all(z['face_max_delta_m']==0 for z in d),'symmetric_reverse_exact':all(rows[i]['sha256']==rows[6-i]['sha256']for i in range(3))}
 z={'readback_sha256':sha(a.readback/'receipt.json'),'ordinary_native_morph_delta_check':out,'scope':'Actual staged target controls, frontal source; prior declared physical gate, no new fit or candidate.'};a.out.write_text(json.dumps(z,indent=2)+'\n');print(json.dumps(z,indent=2))
if __name__=='__main__':main()
