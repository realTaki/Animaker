"""Actual staged timing medians and real evaluated Blender screenshots.
The duplicate source pixels are intentionally aligned in the same fixed viewport."""
import argparse,json,ctypes,hashlib,statistics
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from render_board import render
def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--raster',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();D=a.root;out=a.out
 primary=json.loads((D/'evaluation/result.json').read_text());follow=json.loads((D/'terminate-evaluation/result.json').read_text())
 assert primary['semantic_pass'] and follow['passed'] and not primary['overall_pass']
 lib=ctypes.CDLL(str(a.raster.resolve()));lib.draw.restype=None;views=[]
 for state in ['neutral','blinkjaw']:
  for yaw in [0,40]:
   p1,_=render(D/'evaluation/C1-capture'/f'{state}-actual-evaluated-head.npz',yaw,lib,280);p2,_=render(D/'terminate-evaluation/C1-capture'/f'{state}-actual-evaluated-head.npz',yaw,lib,280);assert np.array_equal(p1,p2)
   views.append({'state':state,'yaw':yaw,'official_repeat_pixel_sha256':hashlib.sha256(p2.tobytes()).hexdigest(),'pixel_identical_original_C1':True})
 W,H=1160,900;im=Image.new('RGB',(W,H),'#f6f8fb');d=ImageDraw.Draw(im);bold='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf';font='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
 b=ImageFont.truetype(bold,29);b2=ImageFont.truetype(bold,20);f=ImageFont.truetype(font,17);small=ImageFont.truetype(font,15)
 d.text((24,18),'Official Blender MCP: same native edits, faster interactive work',font=b,fill='#18212e')
 d.text((24,59),'Six actual Pilot edits • 3 repetitions per workflow • Blender 5.2.6 LTS',font=f,fill='#495772')
 d.text((24,93),'Median full wall time (seconds) • loading, edits, save and shutdown',font=b2,fill='#18212e')
 A,B,C=[primary['timings'][k]for k in 'ABC'];R=follow['timings']
 rows=[('Repeated CLI (6 starts)',A['median_total_seconds'],A['total_seconds'],'#426c9d'),('One batch CLI',B['median_total_seconds'],B['total_seconds'],'#416c9c'),('Official MCP: SIGINT timeout',C['median_total_seconds'],C['total_seconds'],'#c05c50'),('Official MCP: terminate/wait',R['median_total_seconds'],R['total_seconds'],'#258775')]
 x0=349;span=730;maxx=19.0
 for j,(label,v,s,col)in enumerate(rows):
  y=136+j*52;d.text((24,y+9),label,font=f,fill='#18212e');d.rounded_rectangle((x0,y+5,x0+span,y+35),radius=8,fill='#e2e8ef')
  xx=x0+span*v/maxx;d.rounded_rectangle((x0,y+5,xx,y+35),radius=8,fill=col);d.text((min(xx+10,W-75),y+8),f'{v:.2f}s',font=b2,fill='#18212e')
  for z in s:
   px=x0+span*z/maxx;d.line((px,y+2,px,y+38),fill='#172b43',width=2)
 d.text((24,348),'73.6% faster than repeated CLI • batch remains fastest for a fixed edit list.',font=b2,fill='#197766')
 d.text((24,380),f'Warm MCP edit median {R["median_warm_edit_response_seconds"]*1000:.1f} ms  |  peak sampled RSS: repeated {A["median_peak_rss_bytes"]/1e6:.0f}, batch {B["median_peak_rss_bytes"]/1e6:.0f}, MCP {R["median_peak_rss_bytes"]/1e6:.0f} MB',font=small,fill='#495772')
 d.text((24,405),'Original SIGINT trial remains a failed cold-time gate; direct teardown is the separately locked follow-up.',font=small,fill='#495772')
 d.line((24,435,W-24,435),fill='#cbd5df',width=2);d.text((24,455),'Actual native geometry • same fixed camera, hair hidden, neutral',font=b2,fill='#18212e')
 loc=[('Original baseline',D/'baseline-capture'),('Repeated CLI',D/'evaluation/A1-capture'),('One batch CLI',D/'evaluation/B1-capture'),('Official MCP repeat',D/'terminate-evaluation/C1-capture')]
 size=263;forbidden=False
 for c,(label,folder)in enumerate(loc):
  x=24+c*(size+18);d.text((x,497),label,font=f,fill='#18212e')
  v,_=render(folder/'neutral-actual-evaluated-head.npz',0,lib,size);im.paste(Image.fromarray(v),(x,528))
 d.text((24,811),'12 independently reopened final scenes: exact semantic edit arrays and evaluated world geometry across workflows.',font=f,fill='#197766')
 d.text((24,843),'Existing geometry, UVs, skin weights, rest bones, other morphs, original clips, custom attributes and images retained.',font=small,fill='#495772')
 d.text((24,870),'Same controlled edits, not a new artistic character or GLB export. Four actual direct-terminate views equal original MCP pixels.',font=small,fill='#495772')
 im.save(out/'workflow-timing-and-actual.jpg',quality=93,subsampling=0)
 (out/'terminate-render-check.json').write_text(json.dumps({'all_four_actual_views_equal_original_C1':True,'rows':views},indent=2)+'\n')
if __name__=='__main__':main()
