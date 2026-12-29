"""Actual train raster and actual known rim charts, no candidate geometry."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import numpy as np,json
import render
from importlib.util import spec_from_file_location,module_from_spec
D=Path(__file__).resolve().parent
s=spec_from_file_location('r',D/'rechart-preflight.py');r=module_from_spec(s);s.loader.exec_module(r)
font='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf'
def fo(n):return ImageFont.truetype(font,n)
def main():
 a=np.load(D/'observation/rim-rig.npz');b=np.load(D/'observation/exterior-tangent.npz');rim=a['rim_P']-a['origin'];normal=b['normal_local']@a['chart_basis'].T;was=b['qualified']
 W,H=1500,880;im=Image.new('RGB',(W,H),'#f8f6f0');d=ImageDraw.Draw(im)
 d.text((33,24),'Native shoulder: interface observation qualification',font=fo(39),fill='#1c2533');d.text((35,85),'Actual CC0 Siroino PC | one native 219-triangle disk | no A/C candidate or held evaluation',font=fo(23),fill='#434d5c')
 cols=[('Native train view','45 deg / -10 deg') ,('Original planar chart','45 deg / 0 deg'),('One approved repair','40 deg / +5 deg')]
 for k,(head,sub)in enumerate(cols):
  x0=30+490*k;d.text((x0,130),head,font=fo(29),fill='#1c2533');d.text((x0,169),sub,font=fo(22),fill='#555a60')
  if k==0:
   src=Image.open(D/'observation/context-1-private.png').convert('RGB').resize((450,450));im.paste(src,(x0,205));src=Image.open(D/'observation/visible-1-private.png').convert('RGB').resize((155,155));im.paste(src,(x0+280,482));d.rectangle((x0+280,482,x0+434,636),outline='#6c7580',width=2)
   d.text((x0,669),'Known native rim: 57 edges',font=fo(24),fill='#1c2533');d.text((x0,703),'Actual train views expose 43 adjacent',font=fo(22),fill='#50565c');d.text((x0,732),'exterior facets at qualified incidence.',font=fo(22),fill='#50565c')
  else:
   y,p=[(45,0),(40,5)][k-1];B=render.basis(y,p);q=(rim@B)[:,:2];lo=q.min(0);hi=q.max(0);m=(lo+hi)/2;scale=345/max(hi-lo);px=(q-m)*scale;px[:,1]*=-1;px+=np.array([x0+225,430])
   d.rectangle((x0,205,x0+450,655),fill='#edf0f4',outline='#cdd2da',width=2)
   # Actual fixed outline (native known rim). Colour only by original released visibility/tangent qualification and new chart.
   eligible=was&((normal@B)[:,2]>=.25);cr=r.crosses(q);bad=set(u for i,j in cr for u in [i,j])
   for i,v in enumerate(px):
    j=(i+1)%len(px);d.line((tuple(v),tuple(px[j])),fill=('#b94148' if i in bad else '#277878' if eligible[i]else '#c59743'),width=5)
   for v in px:d.ellipse((v[0]-2,v[1]-2,v[0]+2,v[1]+2),fill='#253c55')
   d.text((x0+12,218),'Actual projected rim',font=fo(19),fill='#5b6371')
   d.text((x0+12,620),f'{len(cr)} proper 2D edge crossings',font=fo(21),fill='#a53241' if cr else '#277878')
   n=int(eligible.sum());d.text((x0,669),f'{n}/57 tangent edges ({100*n/57:.1f}%)',font=fo(25),fill='#1c2533');d.text((x0,708),'Projected rim invalid' if cr else 'Simple chart; support below 70%',font=fo(21),fill='#ab3b44')
 d.line((35,775,1464,775),fill='#bfc4c9',width=2)
 d.text((35,795),'Teal: eligible observed tangent  |  ochre: unavailable  |  red: projected intersecting rim edge',font=fo(22),fill='#3e4a56')
 d.text((35,829),'Stop before any fit. A continuous source disk is not necessarily a valid observation chart.',font=fo(23),fill='#253c55')
 im.save(D/'qualification-board.jpg',quality=93,subsampling=0)
if __name__=='__main__':main()
