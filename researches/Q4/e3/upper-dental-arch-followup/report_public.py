"""Reporting-only: correct display units and select independently generated candidate render panels."""
import argparse,json,copy
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from common import sha,dump
def main():
 p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);p.add_argument('--private-eval',type=Path,required=True);p.add_argument('--first-eval',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 raw=json.loads(a.raw.read_text());r=copy.deepcopy(raw)
 for q in [r['source_topology']]+[r['arms'][k]['physical'] for k in 'AB']:
  q['boundsSpanMm']=[v/1000 for v in q['boundsSpanMm']];q['surfaceAreaMm2']/=1e6
 receipts={}
 for n in ['private-held-geometry.jpg','private-held-wire.jpg']:
  assert sha(a.private_eval/n)==sha(a.first_eval/n)==raw['privateBoardSha256'][n];receipts[n]=sha(a.private_eval/n)
 r['reportingCorrection']={'rawResultSha256':sha(a.raw),'reason':'The qualified topology function expects metres; frozen evaluate passed millimetres. Only displayed boundsSpanMm and surfaceAreaMm2 were off by x1000 and x1e6 respectively. Converted those six fields (three objects, two fields), preserved all geometry counts, angles, candidate/control data and all eight tested metrics/gates. Raw source receipt unchanged.','firstAndSerializationRecoveredPrivateBoardsByteExact':receipts}
 dump(a.out/'result-reported.json',r)
 im=Image.open(a.private_eval/'private-held-geometry.jpg').convert('RGB');S=224
 board=Image.new('RGB',(4*S,3*(S+56)+94),(28,34,43));d=ImageDraw.Draw(board);font=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',14);big=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',23)
 d.text((12,9),'Actual original dental-arch fits | A contour vs B contour + known normals',font=big,fill='white')
 d.text((12,38),'Six held cameras; same 384T budget. B reduced visible depth error, but true surface RMS worsened.',font=font,fill='white')
 d.text((12,61),'Strict 4/8 FAIL. Donor pixels deliberately omitted; all numbers measured against actual source.',font=font,fill=(238,180,147))
 for j,v in enumerate(r['held_views']):
  x=(j%2)*2*S;y=94+(j//2)*(S+56);srcy=70+j*(S+50)+30
  for i,k in enumerate('AB'):
   off=(i+1)*S;panel=im.crop((off,srcy,off+S,srcy+S))
   # Only the exact candidate area, no donor pixels.
   board.paste(panel,(x+i*S,y+50));rr=r['arms'][k]['perView'][j]
   d.text((x+i*S+6,y+4),f'{k} yaw {v[0]}° pitch {v[1]}°',font=font,fill='white')
   d.text((x+i*S+6,y+24),f"IoU {rr['IoU']:.3f} | depth {rr['commonDepthMAEMm']:.2f} mm",font=font,fill='white')
 board.save(a.out/'actual-original-candidates.jpg',quality=94)
 dump(a.out/'reporting-receipt.json',{'rawResultSha256':sha(a.raw),'correctedResultSha256':sha(a.out/'result-reported.json'),'originalCandidateBoardSha256':sha(a.out/'actual-original-candidates.jpg'),'selectedBoardPanels':'Crop only original candidate A and B columns of frozen actual held composite. No original donor pixel/texture/geometry. Captions from measured result.','firstAndRecoveredPrivateBoardsExact':receipts,'unchangedGates':r['gates']})
if __name__=='__main__':main()
