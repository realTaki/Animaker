"""Display-only clarification of a chart legend; scientific tracks/receipt unchanged."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import hashlib
H=Path(__file__).resolve().parent;F=H/'tracks/actual-correspondence-audit.jpg';im=Image.open(F).convert('RGB');d=ImageDraw.Draw(im);font=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',14);d.rectangle((0,32,im.width-1,57),fill='#f5f3ee');d.text((10,39),'Green: valid descriptor; yellow: reciprocal + same proxy; red: accepted 3+ view track.',font=font,fill='#263d52');out=H/'tracks/actual-correspondence-audit-captioned.png';im.save(out,optimize=True);print(hashlib.sha256(out.read_bytes()).hexdigest())
