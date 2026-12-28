"""Presentation-only adapter for the already frozen actual PNGs; no rerender or gate changes."""
from pathlib import Path
import hashlib
import runpy
from PIL import ImageFont
D=Path(__file__).resolve().parent
assert hashlib.sha256((D/'evaluate.py').read_bytes()).hexdigest()=='c12f959edfd5e23774d7ca37e91d2da457f56576dffba82c87fab4a3179a212b'
orig=ImageFont.truetype
missing='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
font='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf'
def truetype(name,*args,**kwargs):
    if str(name)==missing and not Path(missing).exists():
        name=font
    return orig(name,*args,**kwargs)
ImageFont.truetype=truetype
runpy.run_path(str(D/'evaluate.py'),run_name='__main__')
