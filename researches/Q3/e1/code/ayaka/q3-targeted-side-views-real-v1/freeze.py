"""Replay adapter for the original actual inline joint-freeze command."""
from pathlib import Path
import json,hashlib,datetime
D=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
if __name__=='__main__':
 assert (D/'evaluation').is_dir() and not list((D/'evaluation').iterdir()) and not (D/'candidate-freeze.json').exists()
 q=json.loads((D/'train/extra-view-decisions.json').read_text())
 files={str(p.relative_to(D)):sha(p)for p in sorted(list(D.glob('*.py'))+list(D.glob('*.md'))+list(D.glob('*.sha256'))+list(D.glob('*.txt'))+list((D/'train').glob('*'))+list((D/'candidate').glob('*')))if p.is_file()}
 f={'createdUTC':datetime.datetime.now(datetime.timezone.utc).isoformat(),'files':files,**{k:q[k]for k in ['baseObservationSHA256','baseCandidateSHA256','baseJointFreezeSHA256']}}
 (D/'candidate-freeze.json').write_text(json.dumps(f,indent=2));print('Freeze',sha(D/'candidate-freeze.json'),len(files),'files')
