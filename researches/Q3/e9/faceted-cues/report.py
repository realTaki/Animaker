"""Presentation from actual frozen held renders and scoring data; no rendering/refitting."""
import json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parent
r=json.loads((D/'result.json').read_text());th='-'.join(map(str,r['selected_threshold']));H=D/'held'
font=lambda n:ImageFont.load_default(size=n)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
views=[('Willow-00','Willow +35 / +15'),('Willow-02','Willow +125 / +15'),('Manju-00','Manju +35 / +15'),('Manju-02','Manju +125 / +15')]
def tile(id,m):
 return Image.open(H/'rgb'/f'{id}-{m}.png').convert('RGB')
def overlay(id):
 b=np.asarray(tile(id,'smooth')).copy(); b=(.53*b+.47*255).astype('u1')
 t=np.load(H/'truth'/f'{id}.npz');rec=json.loads((H/'truth'/f'{id}.json').read_text());flat=b.reshape(-1,3)
 for lk in rec['locks']:
  # Known source-evaluator projections, not estimated from this RGB.
  flat[t[lk['id']+'_circumference']]=[233,163,65]
  flat[t[lk['id']+'_rail']]=[195,30,45]
 return Image.fromarray(b)
def write(name,ids):
 n=250;ww=n*4;hh=75+len(ids)*(n+25)
 out=Image.new('RGB',(ww,hh),'#f7f4ee');d=ImageDraw.Draw(out)
 d.text((10,4),'Visible hair cues | identical actual native meshes',font=font(25),fill='#203240')
 d.text((10,32),'Flat and smooth normals only differ in shading; wire draws real visible native triangle edges.',font=font(15),fill='#203240')
 for j,lab in enumerate(['Smooth geometric normals','Flat triangle normals','Actual triangle wire','True rail red / native rows gold']):d.text((j*n+6,53),lab,font=font(13),fill='#203240')
 for i,(id,lab) in enumerate(ids):
  y=75+i*(n+25);d.text((9,y+3),lab+'  |  fixed held view',font=font(16),fill='#203240')
  for j,md in enumerate(['smooth','flat','wire','truth']):
   im=overlay(id)if md=='truth'else tile(id,md)
   out.paste(im.resize((n,n),Image.Resampling.LANCZOS),(j*n,y+25))
 out.save(D/name,quality=91,subsampling=0)
write('actual-held-faceted-comparison.jpg',views)
# Compact result board with fixed representative images; numbers tied to all 8 held views.
im=Image.new('RGB',(1040,850),'#f7f4ee');g=ImageDraw.Draw(im)
g.text((12,10),'Flat shading exposes facets, not guaranteed semantic rails',font=font(24),fill='#203240')
g.text((12,41),'Actual Willow G42 / Manju R85 | same geometry, camera and light | no reconstruction',font=font(16),fill='#203240')
for i,(role,id) in enumerate([('Willow','Willow-02'),('Manju','Manju-02')]):
 y=78+i*358;g.text((12,y),role+' : fixed +125 yaw / +15 elevation',font=font(19),fill='#203240')
 for j,md in enumerate(['smooth','flat','wire']):
  x=j*228;g.text((x+9,y+24),md,font=font(15),fill='#203240');im.paste(tile(id,md).resize((228,228),Image.Resampling.LANCZOS),(x,y+45))
 g.text((692,y+25),'Held aggregate (all 4 views)',font=font(16),fill='#203240')
 a=r['aggregate'][role]
 for j,md in enumerate(['smooth','flat','wire']):
  z=a[md];sy=y+57+j*67
  g.text((692,sy),md.upper(),font=font(15),fill='#203240')
  g.text((692,sy+19),f"rail recall {z['rail_recall']*100:.1f}% | precision {z['rail_precision']*100:.1f}%",font=font(14),fill='#203240')
  g.text((692,sy+37),f"paired width {z['width_supported']}/{z['width_both_visible_eligible']} | row {z['ring_stations_supported']}/{z['ring_stations_visible']}",font=font(14),fill='#203240')
 z=a['smooth'];g.text((12,y+279),f"Actual rail visibility {z['classes']['rail']['visible_fraction']*100:.1f}% | width eligible {z['width_both_visible_eligible']}/96 original stations",font=font(15),fill='#203240')
 g.text((12,y+302),"Matched widths are conditional on true projected endpoints, not automatic correspondence." if role=='Willow' else "Only one paired width eligible; abstain on width generalization.",font=font(15),fill='#203240')
g.text((12,807),'Strict negative: flat loses recall; wire exposes topology but also dense diagonal edge clutter.',font=font(17),fill='#b23245')
im.save(D/'actual-faceted-results.jpg',quality=90,subsampling=0)
print(sha(D/'actual-faceted-results.jpg'),sha(D/'actual-held-faceted-comparison.jpg'))
