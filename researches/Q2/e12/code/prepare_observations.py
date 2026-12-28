"""Private adapter emits masks+labels and existing generated normal observations only."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
P=json.load(open(ROOT/'protocol.json'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 a=argparse.ArgumentParser();a.add_argument('--e9',type=Path,required=True);a=a.parse_args()
 e=a.e9;d=ROOT/'observations';d.mkdir(exist_ok=False)
 f=e/'private-dataset'/'observations'/'cameras.json';assert sha(f)==P['e9_observation_manifest_sha256']
 j=json.load(open(f));rows=[]
 for r in j['train']:
  x=f.parent/r['name'];assert sha(x)==r['sha256']
  # Lazy NPZ only accesses mask and labels. True normals deliberately omitted.
  with np.load(x) as z:
   m=z['mask'];lab=z['labels']
  y=d/r['name'];np.savez_compressed(y,mask=m,labels=lab);rows.append(dict(name=y.name,sha256=sha(y),camera=r['camera'],source_mask_label_container_sha256=sha(x)))
 norms=[e/'ai-stage'/'private-frozen'/'registered-prediction.npz',e/'ai-multiview'/'private-frozen'/'registered-01.npz'];nr=[]
 for k,x in enumerate(norms):
  assert sha(x)==P['e9_registered_normal_existing_sha256'][k]
  with np.load(x) as z:
   assert set(z.files)=={'normal','mask','valid'}
   y=d/f'generated-normal-{k:02d}.npz';np.savez_compressed(y,normal=z['normal'],valid=z['valid'],mask=z['mask'])
  nr.append(dict(path=y.name,sha256=sha(y),original_registered_sha256=sha(x)))
 receipt=dict(scope='Actual source mask and labels (oracle setup); previous fixed generated normal estimates only; no true normal/depth/source P/I in adapter output',train=rows,normal=nr)
 (d/'receipt.json').write_text(json.dumps(receipt,indent=2));print('Exact private sanitized input',sha(d/'receipt.json'))
if __name__=='__main__':main()
