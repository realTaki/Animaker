"""Actual nine unmarked source screenshots vs two independent image annotations.
No candidate is shown if predeclared observation eligibility failed.
"""
from pathlib import Path
import json,argparse
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from triangulate_observed import frames
C={'canthus_negative_inner':'E−i','canthus_negative_outer':'E−o','canthus_positive_inner':'E+i','canthus_positive_outer':'E+o','nose_tip':'N','mouth_negative_commissure':'M−','mouth_positive_commissure':'M+','mouth_midline':'M0','chin_menton':'C','tragus_negative':'T−','tragus_positive':'T+'}
def main(observation,reader1,reader2,aggregate,out):
 D=Path(observation);roster=json.loads((D/'roster.json').read_text());r1=frames(reader1);r2=frames(reader2);a=json.loads(Path(aggregate).read_text())
 W,H=505,290;im=Image.new('RGB',(3*W,3*H+75),'#1a2330');d=ImageDraw.Draw(im)
 d.text((10,8),'Q2/e5 | Actual nine fixed-camera training RGB views | unmarked source (left), independent RGB marks (right)',fill='white')
 d.text((10,25),'Reader 1 amber, Reader 2 cyan. Marks represent visual observations; no 3D oracle, no hidden point inference.',fill='white')
 d.text((10,42),f"Eligible (predeclared): {a['eligible']} | {a['acceptedCount']} repeatable tracks, {len(a['families'])} semantic families | no 3D candidate if gate failed",fill='white')
 for i,v in enumerate(roster):
  f=v['frame'];rgb=Image.open(D/(f+'.png')).convert('RGB');p=np.array(rgb)
  y,x=np.where(np.any(p!=[35,40,49],axis=2));x0=max(0,int(x.min())-9);x1=min(720,int(x.max())+10);y0=max(0,int(y.min())-9);y1=min(720,int(y.max())+10)
  src=rgb.crop((x0,y0,x1,y1));scale=min(240/src.width,247/src.height)
  size=(max(1,round(src.width*scale)),max(1,round(src.height*scale)));src=src.resize(size,Image.Resampling.LANCZOS);marked=src.copy();draw=ImageDraw.Draw(marked)
  for rd,color,side in [(r1[f],(255,195,70),-1),(r2[f],(66,225,245),1)]:
   for k,m in rd.items():
    if k not in C or m.get('visibility')!='visible' or m.get('confidence') not in ('high','medium') or not isinstance(m.get('x'),(int,float)) or not isinstance(m.get('y'),(int,float)):continue
    x=(m['x']-x0)*scale;y=(m['y']-y0)*scale
    draw.ellipse((x-3,y-3,x+3,y+3),outline=color,width=1)
    draw.line((x-4,y,x+4,y),fill=color,width=1);draw.line((x,y-4,x,y+4),fill=color,width=1)
    draw.text((x+5*side-(13 if side<0 else 0),y-8 if side<0 else y+4),C[k],fill=color)
  c=i%3;r=i//3;X=c*W;Y=r*H+67
  d.text((X+8,Y),f"{f}; yaw {v['yaw']:+} elevation {v['elevation']:+}",fill='white')
  for j,p in enumerate([src,marked]):im.paste(p,(X+j*248+(248-size[0])//2,Y+20+(250-size[1])//2))
 im.save(out,quality=91)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('rgb');p.add_argument('reader1');p.add_argument('reader2');p.add_argument('aggregate');p.add_argument('out');a=p.parse_args();main(a.rgb,a.reader1,a.reader2,a.aggregate,a.out)
