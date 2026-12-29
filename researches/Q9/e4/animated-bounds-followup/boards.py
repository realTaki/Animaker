"""Source-derived actual native render board and true observed runtime summaries, no model edits."""
from pathlib import Path
import json,hashlib
from PIL import Image,ImageDraw,ImageFont
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).parent;r=json.load(open(D/'result.json'));c=json.load(open(D/'config.json'));s=Image.open(D/'actual-board.png').convert('RGB');sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert r['actualBoardSHA256']==sha(D/'actual-board.png') and s.size==(1024,3584)
font=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf',16);small=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf',13);bold=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf',24)
T=300;rows=[0,3,4,5,7,9,13];im=Image.new('RGB',(4*T,len(rows)*(T+27)+112),'white');d=ImageDraw.Draw(im)
d.text((8,8),'Actual native animation culling — same pose geometry, different bounds',font=bold,fill='#14283c')
d.text((8,46),'A stock cached bounds | B no-cull reference | C exact dynamic sphere | D conservative per-joint bounds',font=font,fill='#394b5a')
d.text((8,69),'Every C/D frame pixel-exact B; actual Willow late travel disappears under A. Real blink/smile morphs trigger exact fallback.',font=font,fill='#394b5a')
for j,i in enumerate(rows):
 cx=c['cases'][i];q=next(z for z in r['roles'][cx['role']]['arms']['A']['caseQuality']if z['case']==cx['id']);QA=q['vsNoCull']
 for k,arm in enumerate('ABCD'):
  x=k*T;y=112+j*(T+27);tile=s.crop((k*256,i*256,(k+1)*256,(i+1)*256)).resize((T,T),Image.Resampling.NEAREST);im.paste(tile,(x,y))
  n=f"{cx['id']} | {arm}"
  if arm=='A':n+=f" | missing {QA['missingReferenceForeground']:,}px"
  d.text((x+3,y+T+3),n,font=small,fill='#223448')
im.save(D/'actual-compact-bounds-board.jpg',quality=95)
fig,ax=plt.subplots(2,2,figsize=(10.8,7.2),layout='constrained');fig.suptitle('Actual native runtime: A invalid on Willow; B/C/D exact visible. Two warm repeats per role')
colors=['#aeb5bd','#6e89a5','#d19751','#2e8c78']
for j,(role,v)in enumerate(r['roles'].items()):
 for k,(metric,title)in enumerate([('boundUpdateMs','Bounds update only (ms)'),('totalMs','Complete pose + bound + render (ms)')]):
  a=ax[j,k];y=[v['arms'][arm]['timing'][metric]['median'] for arm in 'ABCD'];a.bar(list('ABCD'),y,color=colors)
  a.set_title(role+' | '+title);a.grid(axis='y',alpha=.2);a.set_ylim(0,max(y)*1.18+.02)
  for l,z in enumerate(y):a.text(l,z+max(y)*.035,f'{z:.2f}',ha='center',fontsize=9)
fig.savefig(D/'actual-runtime-timing.png',dpi=150);plt.close(fig)
print('compact',sha(D/'actual-compact-bounds-board.jpg'),'timing',sha(D/'actual-runtime-timing.png'))
