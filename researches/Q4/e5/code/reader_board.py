"""One user-facing actual screenshot/wire comparison, composition only."""
from pathlib import Path
import json,hashlib
from PIL import Image,ImageDraw,ImageFont
R=Path(__file__).resolve().parent;O=R/'evaluation';N=O/'native-render-exposure'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 r=json.load(open(O/'result.json'));b=json.load(open(O/'bvh-result.json'));A,B=[b['arms'][a] for a in 'AB'];im=Image.new('RGB',(1220,1830),(25,30,41));d=ImageDraw.Draw(im);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',19);bold=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',23);sm=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',17)
 d.text((15,9),'Q4/e5 | Actual Pilot head reduction — generic vs semantic edge loops',font=bold,fill='white')
 d.text((15,46),'Same native morph / skin / material transfer · A and B 4,476 triangles each · strict 6/8, overall FAIL',font=font,fill=(224,230,239))
 d.text((15,77),'B keeps 47 / 47 named cycles; mouth displacement RMS 0.432 → 0.135 mm; whole-head RMS 0.058 → 0.238 mm',font=sm,fill=(224,230,239))
 cols=['source','A','B'];labels=['Actual R194 source 17,904T','A | generic geometry QEM','B | semantic cage']
 for k,l in enumerate(labels):d.text((190+k*337,110),l,font=font,fill='white')
 clay=Image.open(O/'actual-clay-wire.jpg').convert('RGB')
 names=[('Neutral front','front',None),('Neutral oblique','oblique',None),('Actual front\ntriangle wire',None,3),('Actual oblique\ntriangle wire',None,4),('Native mouth .48','mouth-mid',None),('Native mouth 1','mouth-open',None)]
 inputs=[]
 for j,(lab,nm,wire) in enumerate(names):
  y=143+j*275;d.multiline_text((10,y+105),lab,font=font,fill='white',spacing=3)
  for i,k in enumerate(cols):
   if nm:
    path=N/f'{k}-{nm}.png';q=Image.open(path).convert('RGB');inputs.append(dict(file=path.name,sha256=sha(path)))
   else:
    x=160+i*225;yy=60+wire*230;q=clay.crop((x,yy,x+220,yy+220))
   im.paste(q.resize((267,267),Image.Resampling.LANCZOS),(190+i*337,y))
 d.text((13,1800),'Native importer comparison + actual triangle wire. No whole-character collision / art acceptance claim.',font=sm,fill=(220,229,237))
 path=O/'actual-reader-comparison.jpg';im.save(path,quality=95)
 (O/'reader-board-receipt.json').write_text(json.dumps(dict(boardSHA256=sha(path),nativeInputs=inputs,clayBoardSHA256=sha(O/'actual-clay-wire.jpg'),aggregateSHA256=sha(O/'result.json'),scope='Composition-only actual native renders and actual raw depth-visible wire crops; no new model/render/geometry changes.'),indent=2))
if __name__=='__main__':main()
