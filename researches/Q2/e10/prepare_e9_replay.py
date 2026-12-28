"""Make an immutable receipt-bound external input tree from an actual e9 replay.

The e9 candidate freeze JSON includes runtime, so its full hash is deliberately
not equivalent to a new run's JSON. This adapter verifies every required
replayed candidate/observation byte hash against original released receipts,
then retains those exact original receipts beside symlinks to verified bytes.
It does not edit or replace the scientific records or any source asset.
"""
import argparse,hashlib,json,shutil
from pathlib import Path
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--replay-e9',type=Path,required=True);p.add_argument('--archived-e9',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    def path(k):return a.archived_e9/'receipts'/k
    cam=path('observation-cameras.json');oracle=path('oracle-fit-freeze.json');front=path('front-generated-fit-freeze.json');multi=path('three-view-generated-fit-freeze.json')
    o=json.loads(oracle.read_text());f=json.loads(front.read_text());m=json.loads(multi.read_text())
    required=[]
    for row in json.loads(cam.read_text())['train']:
        required.append(('private-dataset/observations/'+row['name'],row['sha256']))
    h=o['rows'][0]['arms']['A-hull-front'];required.append(('private-frozen/'+h['name'],h['sha256']))
    required.extend([('ai-stage/private-frozen/E-predicted-split-00.npz',f['candidate']['sha256']),('ai-stage/private-frozen/registered-prediction.npz',f['registered_sha256'])])
    for row in m['rows']:
        required.extend([('ai-multiview/private-frozen/'+row['candidate']['name'],row['candidate']['sha256']),('ai-multiview/private-frozen/'+row['registered_name'],row['registered_sha256'])])
    # Fail closed if a different numerical result is supplied.
    for rel,digest in required:assert sha(a.replay_e9/rel)==digest,rel
    a.output.mkdir(parents=True,exist_ok=False)
    for rel,digest in required:
        x=a.output/rel;x.parent.mkdir(parents=True,exist_ok=True);x.symlink_to((a.replay_e9/rel).resolve());assert sha(x)==digest
    for source,rel in [(cam,'private-dataset/observations/cameras.json'),(oracle,'private-frozen/freeze.json'),(front,'ai-stage/private-frozen/freeze.json'),(multi,'ai-multiview/private-frozen/freeze.json')]:
        x=a.output/rel;shutil.copyfile(source,x);assert sha(x)==sha(source)
    print('Verified exact',len(required),'replayed input byte arrays and retained 4 original receipt metadata files.')
if __name__=='__main__':main()
