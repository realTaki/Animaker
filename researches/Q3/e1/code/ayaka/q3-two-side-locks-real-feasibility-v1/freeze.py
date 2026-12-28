"""Recovered original joint-freeze action for portable external-input replay."""
from pathlib import Path
import hashlib,json,datetime
D=Path(__file__).resolve().parent;B=D.parent/'q3-visible-marker-selection-real-v1';T=D.parent/'q3-targeted-side-views-real-v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
if __name__=='__main__':
 assert not list((D/'evaluation').iterdir())and not (D/'candidate-freeze.json').exists()
 assert len(list((D/'candidate').glob('*.npz')))==2
 for r in (D/'candidate/A-before-B.sha256').read_text().splitlines():
  h,n=r.split(maxsplit=1);assert sha(D/n)==h
 paths=[p for p in D.iterdir()if p.is_file()]+list((D/'train').iterdir())+list((D/'candidate').iterdir())
 data={'createdUTC':datetime.datetime.now(datetime.timezone.utc).isoformat(),'files':{str(p.relative_to(D)):sha(p)for p in sorted(paths)},'anchorCandidateSHA256':sha(T/'candidate/T.json'),'historicalTargetFreezeSHA256':sha(T/'candidate-freeze.json'),'sourceVisibleMaskSHA256':[sha(B/f'train/id-{i:02}.png')for i in range(8)]+[sha(D/f'id-extra-{i:02}.png')for i in range(2)],'priorSourceObsSHA256':sha(B/'train/B-observations.json'),'heldWasEmpty':True}
 (D/'candidate-freeze.json').write_text(json.dumps(data,indent=2));print('freeze',sha(D/'candidate-freeze.json'),len(data['files']))
