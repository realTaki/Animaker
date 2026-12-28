"""Render actual frozen gauge ambiguity curve from aggregate-only receipt."""
import json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
def plot(receipt,result,out):
 f=json.load(open(receipt));rr=json.load(open(result))
 im=Image.new('RGB',(1050,510),(24,29,39));d=ImageDraw.Draw(im);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',15);sm=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',12);bold=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',19)
 d.text((14,8),'Actual silhouette gauge objective | positive vs reversed depth polarity',font=bold,fill='white')
 d.text((14,38),'Fit objective only from source silhouettes. Gold marker = evaluator-only true positive affine scale (not used in fit).',font=font,fill='white')
 for i,row in enumerate(f['rows']):
  a=row['gauge'];b=row['reversedSignDiagnostic'];rg=a['records'];br=b['records'];x0=65+i*520;y0=104;W=420;H=250;xlo=rg[0][0];xhi=rg[-1][0];yhi=max(max(x[2]for x in rg),max(x[2]for x in br))
  def proj(x,y):return x0+(x-xlo)/(xhi-xlo)*W,y0+H-y/yhi*H
  d.text((x0,y0-27),f'{"Front 0°" if i==0 else "Oblique +45°"}  •  source rank {rr["observed"][i]["oracleObservedGaugeDiagnostic"]["rawSpearmanNearPositive"]:.3f}',font=font,fill='white')
  for v in [0,5,10,15,20,25,30]:
   if v<=yhi:
    x,y=proj(xlo,v);d.line((x0,y,x0+W,y),fill=(55,62,76));d.text((x0-32,y-7),str(v),font=sm,fill='white')
  for v in range(0,int(xhi)+1,25):
   if v>=xlo:
    x,y=proj(v,0);d.text((x-8,y+5),str(v),font=sm,fill='white')
  for q,c in [(rg,(61,220,249)),(br,(243,110,146))]:d.line([proj(r[0],r[2]) for r in q],fill=c,width=3)
  x,y=proj(a['scalePxPerP10P90'],a['objectivePx']);d.ellipse((x-5,y-5,x+5,y+5),fill=(61,220,249))
  o=rr['observed'][i]['oracleObservedGaugeDiagnostic'];ox=o['positiveOracleScaleMm']*row['camera']['scale']/1000
  if xlo<=ox<=xhi:
   x,_=proj(ox,0);d.line((x,y0,x,y0+H),fill=(255,213,88),width=2)
  d.text((x0,y0+H+27),'Relative depth scale a (camera pixel units)',font=sm,fill='white')
  d.text((x0,y0+H+50),f'Positive near-optimal scale {a["nearOptimalScaleRangePx"][0]:.1f}–{a["nearOptimalScaleRangePx"][1]:.1f}px ({a["nearOptimalScaleCount"]} candidates)',font=sm,fill='white')
 d.line((70,460,100,460),fill=(61,220,249),width=4);d.text((106,450),'Predeclared near = bright',font=font,fill='white')
 d.line((330,460,360,460),fill=(243,110,146),width=4);d.text((366,450),'Reverse sign diagnostic',font=font,fill='white')
 d.line((590,460,620,460),fill=(255,213,88),width=3);d.text((627,450),'True oracle scale diagnostic only',font=font,fill='white')
 im.save(out,quality=94)
if __name__=='__main__':
 R=Path(__file__).resolve().parents[1];plot(R/'receipts'/'candidate-freeze-public.json',R/'results'/'result.json',R/'results'/'actual-gauge-curves.jpg')
