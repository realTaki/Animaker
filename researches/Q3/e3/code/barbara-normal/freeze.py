"""Recovered original inline freeze action for exact external-source geometry-only replay."""
from pathlib import Path
import hashlib,json,datetime
D=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
if __name__=='__main__':
 assert not list((D/'evaluation').iterdir()) and not (D/'candidate-freeze.json').exists()
 files={str(p.relative_to(D)):sha(p)for p in sorted(list(D.glob('*.py'))+list(D.glob('*.md'))+list(D.glob('*.txt'))+list(D.glob('*.sha256'))+list(D.glob('*.json'))+list(D.glob('*.jpg'))+list((D/'candidate').glob('*')))if p.is_file()}
 (D/'candidate-freeze.json').write_text(json.dumps({'createdUTC':datetime.datetime.now(datetime.timezone.utc).isoformat(),'files':files,'sourceAuthoredTargetNotOpened':True,'heldWasEmpty':True},indent=2))
 print(sha(D/'candidate-freeze.json'),len(files))
