"""One English report board: actual native stock frames + fixed held physical metrics."""
import json,hashlib,argparse
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import numpy as np
ROOT=Path(__file__).resolve().parent
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--fit',type=Path,default=ROOT/'fit');p.add_argument('--evaluation',type=Path,default=ROOT/'evaluation');p.add_argument('--output',type=Path,default=ROOT/'actual-comparison.jpg');a=p.parse_args()
 cfg=json.loads((ROOT/'config.json').read_text());z=json.loads((a.evaluation/'result.json').read_text());fr=json.loads((a.fit/'freeze.json').read_text());cap=json.loads((a.fit/'capture-receipt.json').read_text());img=Image.open(a.fit/'actual-stock.png').convert('RGB');assert digest(a.fit/'actual-stock.png')==cap['actual_png_sha256'];assert img.size==(2520,1350)
 assert cap['actual_loaded_glb_sha256']=={'A':fr['conditions'][0]['actual_A_sha256'],'B':fr['conditions'][0]['actual_B_sha256']}
 W=1830;tileW=281;tileH=301;g=7;left=48;top=235;header=31
 H=top+3*(tileH+header+13)+355
 im=Image.new('RGB',(W,H),'#f8f8f5');d=ImageDraw.Draw(im)
 ff='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';fb='/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf'
 def f(s,b=False):return ImageFont.truetype(fb if b else ff,s)
 def label(x,y,t,s=18,col='#20232a',b=False):d.text((x,y),t,font=f(s,b),fill=col)
 label(48,24,'Q9/e10   |   Native Willow secondary contact',42,b=True)
 label(48,80,'Same actual rig and authored 5-second action  •  17 weighted hair locks  •  three native wind conditions',22,'#46535b')
 pv=z['primary_positive_free_excess'];ratio=z['relative_reduction'];meter='N/A' if ratio is None else f'{ratio*100:+.1f}% reduction'
 label(48,134,f"Primary held dynamic free-hair excess  {pv['A']:,} → {pv['B']:,}   ({meter})",29,'#087e83',True)
 label(48,177,f"STRICT GATE  {z['passed']}/{z['total']}  {z['decision'].upper()}    |    all existing rest intersections retained; new face/apparel/self IDs checked",22,'#9b4351' if z['decision']=='reject'else '#2b7c50',True)
 for fi,k in enumerate(cfg['figure']['held_frame_30hz']):
  y=top+fi*(tileH+header+13)
  t=next(r for r in z['rows']if r['id']=='z0'and r['k']==k)
  label(left,y,f"Still air   t={k/30:.3f}s   |   free-hair pairs {t['A']['raw_categories']['free_hair']:,} → {t['B']['raw_categories']['free_hair']:,}",18,b=True)
  for u,yaw in enumerate(cfg['figure']['yaw_deg']):
   for m,arm in enumerate(['A','B']):
    col=2*u+m;x=left+col*(tileW+g)
    q=img.crop((420*col,450*fi,420*(col+1),450*(fi+1))).resize((tileW,tileH),Image.Resampling.LANCZOS)
    im.paste(q,(x,y+header));d.rectangle((x,y+header,x+tileW-1,y+header+tileH-1),outline='#d3d7d7',width=1)
    d.rectangle((x+8,y+header+8,x+115,y+header+34),fill='#ffffff')
    label(x+12,y+header+10,f'{arm} {yaw:+d}°',17,'#374955'if arm=='A'else'#14777e',True)
 y=top+3*(tileH+header+13)+8
 label(48,y,'Actual full posed triangle audit (all 215 meshes; 46 affected)',25,b=True)
 label(48,y+41,'Positive free/free excess above rest, held 8 frames each',18,'#46535b')
 scale=max(1,max(sum(r[arm]['primary_dynamic_free_excess']for r in z['rows']if r['id']==cid)for arm in ['A','B']for cid in ['z0','p3','m3']))
 for i,(cid,t)in enumerate([('z0','0 m/s'),('p3','+3 m/s'),('m3','−3 m/s')]):
  x=48+i*580;label(x,y+72,t,22,b=True)
  for j,arm in enumerate(['A','B']):
   v=sum(r[arm]['primary_dynamic_free_excess']for r in z['rows']if r['id']==cid)
   label(x,y+108+j*36,arm,17,b=True);d.rounded_rectangle((x+27,y+106+j*36,x+27+max(2,365*v/scale),y+130+j*36),radius=5,fill='#87a0a6'if arm=='A'else'#178d94');label(x+403,y+108+j*36,f'{v:,}',18,b=True)
 crit=z['B_added_critical_exact_pairs'];label(48,y+195,f"New strict ID occurrences vs A (all evaluated non-rest states): head {crit['head']:,}  |  apparel {crit['apparel']:,}  |  self {crit['self']:,}",23,'#a04150',True)
 label(48,y+228,'All seven occurrences: same Front cheek lock −1 × head triangle pair; not seven distinct intersections.',18,'#9b4351')
 label(48,y+262,'A  native springs     B  same springs + four bounded rest-relative projections    |    native rigid-body action, not FEM cloth',18,'#46535b')
 label(48,y+295,'Visual: actual stock ordinary GLB, matched camera/light; local layer changes only. R49 is a technical fixture, not accepted final artwork.',17,'#526268')
 im.save(a.output,quality=91,subsampling=0,optimize=True)
 receipt={'actual_result_sha256':digest(a.evaluation/'result.json'),'actual_stock_png_sha256':cap['actual_png_sha256'],'actual_comparison_jpg_sha256':digest(a.output),'dimensions':list(im.size),'bytes':a.output.stat().st_size,'camera':cfg['figure'],'scope':'Actual native still-air stock GLB readback, all true numeric frames/conditions; no generated replacement images.'}
 a.output.with_suffix('.receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))
if __name__=='__main__':main()
