"""Read-only qualification replay after Q3/e10+e11 exact local source replay, no image generation."""
from pathlib import Path
import os,sys,argparse,subprocess,hashlib,json
H=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--e10-replay',type=Path,required=True);p.add_argument('--e11-replay',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
env={**os.environ,'ANIMAKE_E10_REPLAY':str(a.e10_replay.resolve(strict=True)),'ANIMAKE_E11_REPLAY':str(a.e11_replay.resolve(strict=True)),'PYTHONDONTWRITEBYTECODE':'1'}
subprocess.run([sys.executable,str(H/'qualify.py'),'--image',str(H/'ai-color-sheet.png'),'--out',str(a.out.resolve())],env=env,check=True)
assert (H/'qualification.json').read_bytes()==(a.out/'qualification.json').read_bytes()
want=json.loads((H/'independent-replay.json').read_text())['AI_packet_sha256'];assert hashlib.sha256((a.out/'ai-color-packet.npz').read_bytes()).hexdigest()==want
print('PASS exact qualification, identical rejected AI packet. No fit.')
