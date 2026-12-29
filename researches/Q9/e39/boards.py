"""Actual ordinary stock renders and native held metric plots, no geometry edits."""
from pathlib import Path
import json
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).parent
q=json.load(open(D/'qualification.json'));r=json.load(open(D/'result.json'));g=json.load(open(D/'geometry-result.json'));cfg=json.load(open(D/'config.json'))
FONT='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf'
def font(n):return ImageFont.truetype(FONT,n)
def draw(rows,p,sz):
    w=4*sz+32;h=78+len(rows)*(sz+56);im=Image.new('RGB',(w,h),(248,247,243));d=ImageDraw.Draw(im)
    d.text((12,6),'Native animation keys: same ~50% budget',fill='#111a29',font=font(24))
    d.text((12,38),f'Actual held images | source / uniform A / error-priority B | strict {r["passed"]}/{r["total"]}',fill='#4b5563',font=font(15))
    for j,(role,i)in enumerate(rows):
      y=75+j*(sz+56);v=g['roles'][role]['actualHeldRows'][i];d.text((10,y),f'{role}  t={v["timeSeconds"]:.4f}s | true unseen native subframe',fill='#142131',font=font(16))
      xx=[np.load(D/'held-render'/f'{role}-{a}-h{i:02}.npz')['color'][...,:3]for a in ('Source','A','B')]
      for a,x in enumerate(xx):
        z=Image.fromarray(x).resize((sz,sz),Image.Resampling.LANCZOS);im.paste(z,(8+a*sz,y+26))
      # False-color actual raster differences, equal gain; left=A/right=B; exact pixel correspondence.
      diff=[]
      for x in xx[1:]:
        e=np.abs(xx[0].astype(float)-x.astype(float)).mean(2);p0=np.clip(e/12,0,1)
        diff.append(np.stack([p0,np.minimum(p0*.65,1),np.minimum(p0*.12,1)],axis=2))
      z=np.concatenate([diff[0],diff[1]],axis=1);z=Image.fromarray(np.uint8(z*255)).resize((sz,sz),Image.Resampling.LANCZOS);im.paste(z,(8+3*sz,y+26))
      labels=['Original dense','A: uniform','B: source error','Actual |RGB error| A / B']
      for k,txt in enumerate(labels):d.text((10+k*sz,y+sz+29),txt,fill='#17222e',font=font(13))
    im.save(D/p,quality=94)
rows=[(role,i)for role in ('Willow','Pilot')for i in cfg['renderHeldIndices']]
draw(rows,'actual-key-budget-all.jpg',240)
draw([('Willow',1),('Willow',10),('Pilot',1),('Pilot',10)],'actual-key-budget-compact.jpg',275)
fig,ax=plt.subplots(2,2,figsize=(11,6.5),layout='constrained')
for i,role in enumerate(('Willow','Pilot')):
    rr=g['roles'][role]['actualHeldRows'];t=[x['timeSeconds']for x in rr];a=r['roles'][role]['heldGeometry'];colors={'A':'#d97736','B':'#347e88'}
    for arm in ('A','B'):
        ax[i,0].plot(t,[x['arms'][arm]['worldPositionErrorMm']['P95']for x in rr],'-o',label=arm,color=colors[arm]);ax[i,1].plot(t,[x['arms'][arm]['worldVelocityErrorMmPerSecond']['P95']for x in rr],'-o',label=arm,color=colors[arm])
    ax[i,0].axhline(1,color='k',ls=':',alpha=.5);ax[i,1].axhline(50,color='k',ls=':',alpha=.5)
    ax[i,0].set(title=f'{role}: held native world position P95',ylabel='mm');ax[i,1].set(title=f'{role}: held native velocity error P95',ylabel='mm/s')
    for z in ax[i]:z.set_xlabel('native clip time (s)');z.legend();z.grid(alpha=.17)
fig.savefig(D/'actual-key-budget-metrics.png',dpi=170);plt.close(fig)
