"""Actual ordinary native source/A/B compositing and visible owner proof. No source redraw."""
from pathlib import Path
import json,hashlib
from PIL import Image,ImageDraw,ImageFont
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).parent;E=D/'evaluation';r=json.load(open(E/'result.json'));rows={x['id']:x for x in r['results']};s=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();font=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf',15);small=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf',13);bold=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf',23)
T=300;roster=['Willow-static-0','Willow-blink-2','Willow-smile','Pilot-static-1','Pilot-authored-blink-3','Pilot-idle-look'];im=Image.new('RGB',(4*T,len(roster)*(T+28)+88),'white');d=ImageDraw.Draw(im)
d.text((8,8),'Actual native source and screen ink: generic vs selective owners',font=bold,fill='#14283c')
d.text((8,43),f"Native RGB (no added ink) | A generic | B selective | actual visible owner groups. Locked gates: {r['passed']}/{r['total']}.",font=font,fill='#394b5a')
d.text((8,65),'No source mesh/rig/material changes; A/B only overlay actual view buffers. Purple = visible optical owner.',font=font,fill='#394b5a')
for j,k in enumerate(roster):
 for i,arm in enumerate(['native','A','B','owners']):
  x=i*T;y=88+j*(T+28);p=Image.open(E/f'{k}-{arm}.png').convert('RGB').resize((T,T),Image.Resampling.LANCZOS);im.paste(p,(x,y));tag=f'{k} | {arm}'
  if arm in ['A','B']:tag+=f" false optical {rows[k]['arms'][arm]['actualFalseOpticalMouthZonePxFine']}"
  d.text((x+3,y+T+4),tag,font=small,fill='#23384b')
im.save(D/'actual-native-outline-board.jpg',quality=94)
T=320;roster2=['Willow-static-0','Willow-blink-2','Pilot-static-1'];im=Image.new('RGB',(3*T,len(roster2)*(T+28)+73),'white');d=ImageDraw.Draw(im)
d.text((8,8),'Actual source, generic added ink and owner-protected added ink',font=bold,fill='#14283c')
d.text((8,42),'Same frozen actual color/depth/normal geometry, not re-painted face. Actual native morph/pose.',font=font,fill='#394b5a')
for j,k in enumerate(roster2):
 for i,arm in enumerate(['native','A','B']):
  x=i*T;y=73+j*(T+28);p=Image.open(E/f'{k}-{arm}.png').convert('RGB');im.paste(p,(x,y));d.text((x+3,y+T+4),f'{k} | {arm}',font=font,fill='#23384b')
im.save(D/'actual-compact-outline.jpg',quality=95)
fig,ax=plt.subplots(1,2,figsize=(10,4.4),layout='constrained');fig.suptitle('Actual held geometric edge/false-ink proxies; not artist ground truth')
for j,(role,z)in enumerate(r['roles'].items()):
 x=np.arange(3)+j*.24
 vals=[z['A']['actualFalseInkPxFine'],z['A']['actualFalseOpticalMouthZonePxFine'],z['A']['actualAugmentedInkOnVisibleOpticalMouthOwnerPxFine']]
 bas=[z['B']['actualFalseInkPxFine'],z['B']['actualFalseOpticalMouthZonePxFine'],z['B']['actualAugmentedInkOnVisibleOpticalMouthOwnerPxFine']]
 ax[0].bar(x,[(b/a if a else 0)*100 for a,b in zip(vals,bas)],width=.22,label=role)
 x1=np.arange(2)+j*.25;ax[1].bar(x1,[100*z['B']['exteriorRecall'],100*z['B']['internalDepthRecall']],width=.23,label=role)
ax[0].axhline(100,color='#8c4545',lw=1,ls='--');ax[0].set_xticks(np.arange(3)+.12,['False all','False optics','Ink on optics']);ax[0].set_ylabel('B as % of A (lower better)')
ax[1].set_xticks(np.arange(2)+.125,['Exterior','Internal depth']);ax[1].set_ylabel('Actual B coverage %');ax[1].set_ylim(90,100.5)
for a in ax:a.grid(axis='y',alpha=.25);a.legend()
fig.savefig(D/'actual-outline-metrics.png',dpi=160);plt.close(fig)
print('actual compact',s(D/'actual-compact-outline.jpg'),'board',s(D/'actual-native-outline-board.jpg'),'chart',s(D/'actual-outline-metrics.png'))
