"""Rebuild the exact selected registered 448-pixel crops from archived genuine sources."""
from pathlib import Path
import json,hashlib
from PIL import Image
root=Path(__file__).resolve().parent
cfg=json.loads((root/'config.json').read_text())
info=json.loads((root/'input-acquisition.json').read_text())
for r in cfg['roster']:
 role=r['role']
 src=root/'inputs/official-human.jpg' if role=='human' else root/'inputs'/role/f"{info[role]['rosterFrames'].index(r['frame'])+1:03d}.png"
 im=Image.open(src).convert('RGB').crop(tuple(r['crop'])).resize((448,448),Image.Resampling.BILINEAR)
 dest=root/'inputs'/r['input'];im.save(dest)
 if hashlib.sha256(dest.read_bytes()).hexdigest()!=r['sha256']:
  raise RuntimeError(f"Registered crop differs for {r['input']}; reproduce the original decoder/Pillow versions before comparing scores.")
print('All 10 exact preprediction registered crops reproduced.')
