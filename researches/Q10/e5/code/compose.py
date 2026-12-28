"""Single real screenshot contact sheet and predeclared result bars; no new render or fit."""
from common import *
from PIL import ImageDraw,ImageFont
import argparse,math
def font(n,b=False):return ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-'+('Bold'if b else'Regular')+'.ttf',n)
def main():
 p=argparse.ArgumentParser();p.add_argument('--source-crops',type=Path,required=True);args=p.parse_args();O=D/'evaluation';r=json.loads((O/'result.json').read_text());d0=json.loads((O/'stock-pixels-private.json').read_text());C={x['id']:x for x in d0['cases']};R={x['id']:x for x in r['conditionRows']};W0=1640;H0=3630;im=Image.new('RGB',(W0,H0),(23,30,42));d=ImageDraw.Draw(im);white=(241,245,250);muted=(170,187,202);cyan=(113,195,218);gold=(235,172,87);teal=(151,200,171)
 def tx(x,y,s,n=22,b=False,c=white):d.text((x,y),s,font=font(n,b),fill=c)
 def image(x,y,data,ww,hh):im.paste(Image.fromarray(decode(data)).resize((ww,hh),Image.Resampling.LANCZOS),(x,y))
 tx(16,15,'Q10/e5 | Actual Willow: normal toon vs. head-local semantic shadow',34,True);tx(16,57,'Same original c617 geometry, authored normals and palette; 14 other materials remain identical. Runtime shader only.',21,c=muted)
 tx(16,89,'Historical source: unknown lighting, approximate cameras. Source reference is not a moving-light ground truth.',21,c=muted)
 sx=248;tw=270;th=337
 for i,v in enumerate(P['camera']['sourceDesignViews']):
  f=v['frame'];x=sx+i*276;tx(x,126,f'f{f:03d} | {v["yaw"]:.0f}°'+(' check'if f in (190,210)else''),20,True,gold if f in (190,210)else cyan)
 for k,title in enumerate(['Source design','A · Normal toon','B · Semantic']):
  y=153+k*367;tx(12,y+3,title,22,True);tx(12,y+32,'Neutral key'if k else'Actual source',17,c=muted)
  for i,v in enumerate(P['camera']['sourceDesignViews']):
   f=v['frame'];x=sx+i*276
   if k==0:im.paste(Image.open(args.source_crops/f'source-bare-{f}.jpg').convert('RGB').resize((tw,th),Image.Resampling.LANCZOS),(x,y))
   else:
    a='AB'[k-1];image(x,y,C['source'+str(f)][a]['color'],tw,th);m=R['source'+str(f)]['arms'][a]['historicalDesign'];tx(x,y+340,f'BA {m["balancedAccuracy"]:.3f}',18,c=muted)
 # Hold every camera x every light, actual images, not selected winner.
 y=1263;d.line((12,y-8,W0-12,y-8),fill=(77,90,106),width=2);tx(15,y,'Held actual cameras and six fixed world key directions',28,True);tx(15,y+37,'Readability: less hard-band contact near real eye / ink / mouth, not a preference score.',20,c=muted)
 x0=212;tileW=234;tileH=292;stepX=237
 for j,l in enumerate(P['light']['held']):tx(x0+j*stepX,y+71,f'{l["yaw"]:+}° / {l["elevation"]}°',20,True)
 yy=y+101
 # Crop all held color thumbnails to same width/height after display, keep all original model heads.
 # Layout 4×2 rows, use 208x260 to keep useful width and size.
 tileH=240;tileW=192;stepX=237
 for i,v in enumerate(P['camera']['heldActualCameras']):
  for k,a in enumerate('AB'):
   Y=yy+(2*i+k)*267;tx(12,Y+6,f'{a} · {v["yaw"]:+}°',22,True,cyan if a=='A'else teal);tx(12,Y+36,f'pitch {v["pitch"]:+}°',18,c=muted)
   for j,l in enumerate(P['light']['held']):
    x=x0+j*stepX;case=f'held{i}_{j}';image(x,Y,C[case][a]['color'],tileW,tileH);m=R[case]['arms'][a]['edgeContactRate'];tx(x,Y+242,f'contact {100*m:.1f}%',17,c=muted)
 # Current y last 1364+7*267+267=3500, need separate bottom summary; use taller canvas by adjusting below outside this region.
 # Actual board all held rows + numeric result, append compact bottom with actual pose.
 # Extend image after holding original exact screenshot layout.
 end=yy+8*267+10;Hnew=end+570
 out=Image.new('RGB',(W0,Hnew),(23,30,42));out.paste(im.crop((0,0,W0,end)),(0,0));im=out;d=ImageDraw.Draw(im)
 y=end;d.line((12,y,W0-12,y),fill=(77,90,106),width=2);tx(15,y+9,'Rigid pose check at the same fixed world key, no native expression rig',27,True)
 # Actual B resting/fixed/co-rotated and A fixed shown, all native actual.
 px=15;py=y+55;pw=198;ph=247
 for i,(label,k,arm)in enumerate([('B rest','poserest','B'),('B turned, fixed key','posefixed','B'),('B co-rotate','poseco','B'),('A turned, fixed key','posefixed','A')]):
  x=px+i*(pw+12);image(x,py,C[k][arm]['color'],pw,ph);tx(x,py+ph+4,label,18,True)
 tx(865,py+8,'Co-rotated actual skin',22,True);tx(865,py+39,'A/B class 100%, RGB MAE 0',22,c=teal)
 tx(865,py+79,'Fixed-world pose shade change',22,True);tx(865,py+110,'A 6.80pp  |  B 4.16pp',24,c=gold);tx(865,py+145,'Threshold 5pp → G5 FAIL',23,True,c=gold)
 tx(865,py+185,'Original stock GLB returned exact pixels.',20,True);tx(865,py+215,'The shader/driver is not in plain GLB.',19,c=muted)
 y+=348;d.rounded_rectangle((8,y,W0-8,Hnew-13),radius=12,fill=(32,43,55))
 tx(20,y+13,'Measured held improvements and remaining tradeoffs',25,True)
 x=20;tx(x,y+53,'Band contact near features',21,True);tx(x,y+84,'A 2.141%  →  B 0.717%',23,c=teal);tx(x,y+112,'−66.5%; dark contrast non-regressed',18,c=muted)
 x=580;tx(x,y+53,'Historical design check BA',21,True);tx(x,y+84,'A .718  →  B .777',23,c=teal);tx(x,y+112,'Unknown source light, two source views',18,c=muted)
 x=1110;tx(x,y+53,'Strict FAIL  |  5/6 numeric',23,True,c=gold);tx(x,y+84,'Pose response guard failed',20,c=gold);tx(x,y+112,'No full art or preference claim',18,c=muted)
 tx(20,y+160,'B cleans small facial streaks but can flatten nose relief; actual fixed ear pigment remains pale under strong side/rear key.',20,c=white)
 tx(20,y+192,'A/B raw normal, geometry, original palette and other material storage same; actual fresh stock default is unchanged.',18,c=muted)
 im.save(O/'actual-comparison.jpg',quality=90,subsampling=0,optimize=True);print('board',sha(O/'actual-comparison.jpg'),im.size)
if __name__=='__main__':main()
